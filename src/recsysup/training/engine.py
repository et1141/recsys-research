"""RecBole execution with run-local exports, deadlines and trusted restoration.

RecBole owns optimization, checkpoint selection, masking and standard metrics.
The small Trainer adapter adds resource checks and exports its evaluated scores.
Run one invocation per process: RecBole's TensorBoard uses the working directory.
"""

import hashlib
import json
from collections.abc import Callable
from contextlib import chdir, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any, TextIO, cast

import numpy as np
import torch

from recsysup.models.profile import ProfileLightGCN
from recsysup.recbole_compat import apply_numpy2_compat

apply_numpy2_compat()
from recbole.evaluator.metrics import MRR, NDCG, Hit, Recall
from recbole.trainer import Trainer


def metric_names(result, split):
    return {
        f"{split}/{key.replace('hit@', 'hitrate@')}": float(value)
        for key, value in result.items()
    }


def checkpoint_identity(benchmark):
    digest = hashlib.sha256()
    for key, tensor in sorted(
        benchmark.train_loader.dataset.inter_feat.interaction.items()
    ):
        digest.update(key.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.cpu().numpy().tobytes())
    return {
        "user_tokens": benchmark.user_tokens.tolist(),
        "item_tokens": benchmark.item_tokens.tolist(),
        "training_sha256": digest.hexdigest(),
    }


def load_checkpoint(path, model, benchmark):
    """Restore a trusted native checkpoint for evaluation, never claim exact resume."""
    path = Path(path)
    identity = json.loads(
        path.with_suffix(".identity.json").read_text(encoding="utf-8")
    )
    if identity != {**checkpoint_identity(benchmark), "model": type(model).__name__}:
        raise ValueError("checkpoint model, token map or training data differs")
    state = torch.load(
        path, map_location=benchmark.config["device"], weights_only=False
    )
    for key in (
        "embedding_size",
        "n_layers",
        "loss_type",
    ):
        if state["config"][key] != benchmark.config[key]:
            raise ValueError(f"checkpoint configuration differs: {key}")
    model.load_state_dict(state["state_dict"])
    model.load_other_parameter(state.get("other_parameter"))
    return state


class RunTrainer(Trainer):
    """Use native training/evaluation; add bounded execution and prediction export."""

    def __init__(self, config, model, *, deadline=None):
        super().__init__(config, model)
        self.deadline = deadline
        self.export: TextIO | None = None
        self.benchmark: Any = None
        self.loss_components: dict[str, float] = {}

    def check_budget(self):
        if self.deadline is not None and monotonic() >= self.deadline:
            raise TimeoutError("training wall-time budget exhausted")

    def _train_epoch(self, train_data, epoch_idx, loss_func=None, show_progress=False):
        calculate_loss = cast(
            Callable[[Any], torch.Tensor | tuple[torch.Tensor, ...]],
            loss_func or self.model.calculate_loss,
        )

        # Accumulate on device until the epoch ends. Keep RecBole's scalar loss.
        component_sums: dict[str, torch.Tensor] = {}
        model = self.model
        lightgcn = (
            model if loss_func is None and isinstance(model, ProfileLightGCN) else None
        )

        def checked_loss(interaction):
            self.check_budget()
            if lightgcn is not None:
                loss, components = lightgcn.calculate_loss_with_components(interaction)
                for name, component in components.items():
                    value = component.detach().reshape(())
                    if name not in component_sums:
                        component_sums[name] = value.to(torch.float64, copy=True)
                    else:
                        component_sums[name].add_(value)
            else:
                loss = calculate_loss(interaction)
            total = cast(torch.Tensor, sum(loss)) if isinstance(loss, tuple) else loss
            if not torch.isfinite(total).all():
                raise FloatingPointError("non-finite training loss")
            return loss

        result = super()._train_epoch(
            train_data, epoch_idx, checked_loss, show_progress
        )
        self.check_budget()
        self.loss_components = (
            dict(
                zip(
                    component_sums,
                    torch.stack(list(component_sums.values())).tolist(),
                    strict=True,
                )
            )
            if component_sums
            else {}
        )
        return result

    def _full_sort_batch_eval(self, batched_data):
        self.check_budget()
        interaction, scores, positive_u, positive_i = super()._full_sort_batch_eval(
            batched_data
        )
        if self.export is not None:
            # Same torch.topk and metric implementations as RecBole's collector.
            topk = torch.topk(scores, max(self.config["topk"]), dim=-1).indices
            positive = torch.zeros_like(scores, dtype=torch.int)
            positive[positive_u, positive_i] = 1
            hits = positive.gather(1, topk).cpu().numpy()
            counts = positive.sum(dim=1).cpu().numpy()
            arrays = {
                "ndcg": NDCG(self.config).metric_info(hits, counts),
                "recall": Recall(self.config).metric_info(hits, counts),
                "hitrate": Hit(self.config).metric_info(hits),
                "mrr": MRR(self.config).metric_info(hits),
            }
            users = interaction[self.config["USER_ID_FIELD"]].tolist()
            for row, user in enumerate(users):
                ranked = topk[row][torch.isfinite(scores[row, topk[row]])].tolist()
                relevant = positive_i[positive_u == row].tolist()
                record = {
                    "user_id": str(self.benchmark.user_tokens[user]),
                    "top_items": [str(self.benchmark.item_tokens[i]) for i in ranked],
                    "relevant_items": [
                        str(self.benchmark.item_tokens[i]) for i in sorted(relevant)
                    ],
                    "metrics": {
                        f"{name}@{k}": float(values[row, k - 1])
                        for name, values in arrays.items()
                        for k in self.config["topk"]
                    },
                }
                self.export.write(json.dumps(record) + "\n")
        return interaction, scores, positive_u, positive_i


def evaluate_with_trainer(trainer, benchmark, split, output_path=None):
    if split not in ("valid", "test"):
        raise ValueError("split must be valid or test")
    loader = getattr(benchmark, f"{split}_loader")
    trainer.benchmark = benchmark
    with (
        Path(output_path).open("w", encoding="utf-8")
        if output_path is not None
        else nullcontext(None)
    ) as export:
        trainer.export = export
        try:
            return metric_names(trainer.evaluate(loader, load_best_model=False), split)
        finally:
            trainer.export = None


def evaluate(model, benchmark, *, split, settings=None, output_path=None):
    """Native full-sort evaluation; optional per-user export uses native metrics."""
    output_path = Path(output_path).resolve() if output_path is not None else None
    with TemporaryDirectory(prefix="recsysup-eval-") as temporary:
        directory = (
            Path(output_path).resolve().parent if output_path else Path(temporary)
        )
        benchmark.config["checkpoint_dir"] = str(directory)
        with chdir(directory):
            trainer = RunTrainer(benchmark.config, model)
            try:
                trainer.eval_collector.data_collect(benchmark.train_loader)
                return evaluate_with_trainer(trainer, benchmark, split, output_path)
            finally:
                trainer.tensorboard.close()


def fit_model(
    benchmark, model, output_dir, *, on_epoch=None, max_seconds=None, evaluate_test=True
):
    """Fit and evaluate with RecBole; caller owns run identity and tracking."""
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark.config["checkpoint_dir"] = str(output_dir)
    started = monotonic()
    deadline = None if max_seconds is None else started + max_seconds
    with chdir(output_dir):
        trainer = RunTrainer(benchmark.config, model, deadline=deadline)
        checkpoint = output_dir / "best.pt"
        trainer.saved_model_file = str(checkpoint)
        checkpoint.with_suffix(".identity.json").write_text(
            json.dumps(
                {**checkpoint_identity(benchmark), "model": type(model).__name__},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        try:
            with (output_dir / "epochs.jsonl").open("w", encoding="utf-8") as log:

                def progress(epoch, score):
                    record = {
                        "epoch": epoch + 1,
                        "elapsed_seconds": monotonic() - started,
                        "train/loss": trainer.train_loss_dict[epoch],
                        **trainer.loss_components,
                        "valid/ndcg@10": float(score),
                    }
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    if on_epoch:
                        on_epoch(record)

                trainer.fit(
                    benchmark.train_loader,
                    benchmark.valid_loader,
                    verbose=False,
                    callback_fn=progress,
                )
            state = load_checkpoint(checkpoint, model, benchmark)
            metrics = {}
            for split in ("valid", "test") if evaluate_test else ("valid",):
                metrics.update(
                    evaluate_with_trainer(
                        trainer, benchmark, split, output_dir / f"{split}-topk.jsonl"
                    )
                )
            result = {
                "metrics": metrics,
                "best_epoch": state["epoch"] + 1,
                "epochs_completed": len(trainer.train_loss_dict),
                "checkpoint": str(checkpoint),
                "elapsed_seconds": monotonic() - started,
                "engine": "recbole",
                "evaluation_protocol": "recbole-full-sort-v1",
            }
            (output_dir / "ranking.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            return result
        finally:
            trainer.tensorboard.close()
