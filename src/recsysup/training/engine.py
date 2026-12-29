"""RecBole fitting for one run: deadline, finite losses, loss components, exports.

Stage 1 trains with early stopping on the view's eval loader (VALID), reloads the
best checkpoint and re-evaluates VALID, which must equal the best epoch's result.
Stage 2 trains a fixed number of epochs without evaluation and evaluates TEST
once with the last checkpoint. Run one fit per process: RecBole's TensorBoard
writer uses the working directory.
"""

import json
from contextlib import chdir
from pathlib import Path
from time import monotonic

import torch

from recsysup.recbole_compat import apply_numpy2_compat

apply_numpy2_compat()
from recbole.evaluator import Collector, Evaluator
from recbole.evaluator.metrics import MRR, NDCG, Hit, Recall
from recbole.trainer import Trainer
from recbole.utils import init_seed


def seed(value: int) -> None:
    init_seed(value, reproducibility=True)


def metric_names(result: dict, split: str) -> dict[str, float]:
    return {
        f"{split}/{key.replace('hit@', 'hitrate@')}": float(value)
        for key, value in result.items()
    }


class RunTrainer(Trainer):
    """Native training and evaluation plus per-epoch history and checks."""

    def __init__(self, config, model, *, deadline=None, on_epoch=None):
        super().__init__(config, model)
        self.deadline = deadline
        self.on_epoch = on_epoch
        self.history: list[dict] = []
        self.emit_after_train = True
        self.export = None
        self.native = None

    def check_budget(self):
        if self.deadline is not None and monotonic() >= self.deadline:
            raise TimeoutError("training wall-time budget exhausted")

    def _train_epoch(self, train_data, epoch_idx, loss_func=None, show_progress=False):
        weight = float(self.config["similarity_weight"] or 0)
        components = getattr(self.model, "loss_components", None)
        sums: dict[str, float] = {}

        def checked_loss(interaction):
            self.check_budget()
            if components is None:
                parts, total = {}, self.model.calculate_loss(interaction)
            else:
                # calculate_loss = base + weight * profile (model contract);
                # one forward pass gives the total and its logged parts.
                parts = components(interaction)
                total = parts["base"]
                if weight:
                    total = total + weight * parts["profile"]
            if not torch.isfinite(total).all():
                raise FloatingPointError("non-finite training loss")
            for name, value in {"loss": total, **parts}.items():
                key = "train/loss" if name == "loss" else f"train/{name}_loss"
                sums[key] = sums.get(key, 0.0) + float(value.detach())
            sums["batches"] = sums.get("batches", 0) + 1
            return total

        result = super()._train_epoch(
            train_data, epoch_idx, checked_loss, show_progress
        )
        self.check_budget()
        batches = sums.pop("batches", 1)
        record = {"epoch": epoch_idx + 1, **{k: v / batches for k, v in sums.items()}}
        self.history.append(record)
        if self.emit_after_train and self.on_epoch:
            self.on_epoch(record)
        return result

    def after_valid(self, epoch_idx, score):
        self.history[-1]["valid/ndcg@10"] = float(score)
        if self.on_epoch:
            self.on_epoch(self.history[-1])

    def _full_sort_batch_eval(self, batched_data):
        self.check_budget()
        interaction, scores, positive_u, positive_i = super()._full_sort_batch_eval(
            batched_data
        )
        if self.export is not None:
            self._export(interaction, scores, positive_u, positive_i)
        return interaction, scores, positive_u, positive_i

    def _export(self, interaction, scores, positive_u, positive_i):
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
        items = self.native.item_tokens
        users = interaction[self.config["USER_ID_FIELD"]].tolist()
        for row, user in enumerate(users):
            ranked = topk[row][torch.isfinite(scores[row, topk[row]])].tolist()
            relevant = sorted(positive_i[positive_u == row].tolist())
            record = {
                "user_id": str(self.native.user_tokens[user]),
                "top_items": [str(items[i]) for i in ranked],
                "relevant_items": [str(items[i]) for i in relevant],
                "metrics": {
                    f"{name}@{k}": float(values[row, k - 1])
                    for name, values in arrays.items()
                    for k in self.config["topk"]
                },
            }
            self.export.write(json.dumps(record) + "\n")

    def evaluate_split(self, native, split, export_path=None):
        """Evaluate the current model with the protocol metrics plus GAUC.

        GAUC (per-user AUC over all unmasked items) sorts all scores, so it is
        too slow for every epoch. RecBole weights each user's AUC by the number
        of targets; the other metrics weight users equally.
        """
        self.native = native
        keys = ("topk", "device", "eval_args", "metric_decimal_place")
        config = {key: self.config[key] for key in keys}
        config["metrics"] = [*self.config["metrics"], "GAUC"]
        per_epoch = self.eval_collector, self.evaluator
        self.eval_collector, self.evaluator = Collector(config), Evaluator(config)
        stream = export_path.open("w", encoding="utf-8") if export_path else None
        self.export = stream
        try:
            result = self.evaluate(native.eval_loader, load_best_model=False)
            return metric_names(result, split)
        finally:
            self.eval_collector, self.evaluator = per_epoch
            self.export = None
            if stream:
                stream.close()


def truncated(completed: int, epochs: int, cur_step: int, stopping_step: int) -> bool:
    """Stage 1 ended because the epoch budget ran out, not by early stopping.

    RecBole stops when ``cur_step`` (evaluations since the best one) exceeds
    ``stopping_step``, which can happen in the last epoch too.
    """
    return completed == epochs and cur_step <= stopping_step


def fit(
    native, model, run_dir, *, stage, on_epoch=None, max_seconds=None, save_topk=False
):
    """Fit, restore the stage's checkpoint, evaluate its split; return results."""
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    native.config["checkpoint_dir"] = str(run_dir)
    started = monotonic()
    deadline = None if max_seconds is None else started + max_seconds
    split = "valid" if stage == 1 else "test"
    with chdir(run_dir):
        trainer = RunTrainer(native.config, model, deadline=deadline, on_epoch=on_epoch)
        trainer.emit_after_train = stage == 2
        checkpoint = run_dir / "model.pt"
        trainer.saved_model_file = str(checkpoint)
        try:
            _, best = trainer.fit(
                native.train_loader,
                native.eval_loader if stage == 1 else None,
                verbose=False,
                saved=True,
                callback_fn=trainer.after_valid,
            )
            # Written by this process just now; RecBole pickles its Config.
            state = torch.load(
                checkpoint, map_location=native.config["device"], weights_only=False
            )
            model.load_state_dict(state["state_dict"])
            model.load_other_parameter(state.get("other_parameter"))
            path = run_dir / f"{split}-topk.jsonl" if save_topk else None
            metrics = trainer.evaluate_split(native, split, path)
            epochs = native.config["epochs"]
            completed = len(trainer.train_loss_dict)
            best_epoch = state["epoch"] + 1
            if stage == 1:
                expected = metric_names(best, "valid")
                # Every per-epoch metric must match; GAUC has no per-epoch value.
                if {*expected, "valid/gauc"} != metrics.keys() or any(
                    abs(metrics[k] - expected[k]) > 1e-9 for k in expected
                ):
                    raise RuntimeError("restored checkpoint does not reproduce VALID")
            elif completed != epochs or best_epoch != epochs:
                raise RuntimeError("stage 2 did not train the fixed number of epochs")
            return {
                "metrics": metrics,
                "best_epoch": best_epoch,
                "epochs_completed": completed,
                "truncated": stage == 1
                and truncated(
                    completed, epochs, trainer.cur_step, native.config["stopping_step"]
                ),
                "elapsed_seconds": monotonic() - started,
            }
        finally:
            trainer.tensorboard.close()
