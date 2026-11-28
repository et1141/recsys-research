"""Fixed-split LightGCN with the experiment-002 ranking and L2 protocol.

The graph is constructed only from benchmark.train. The RecBole BPR loader is
reused for its shared token map and uniform train-history negative sampler.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from recsysup.models.lightgcn import LightGCN, normalized_bipartite_graph
from recsysup.training.ranking import (
    Benchmark,
    BPRSettings,
    load_benchmark,
    rank_candidates,
    save_checkpoint,
    seed_everything,
    similarity_penalty,
    user_metrics,
    validate_neighbours,
)


@dataclass(frozen=True)
class LightGCNSettings(BPRSettings):
    n_layers: int = 3

    def __post_init__(self):
        super().__post_init__()
        if (
            not isinstance(self.n_layers, Integral)
            or isinstance(self.n_layers, bool)
            or self.n_layers < 0
        ):
            raise ValueError("n_layers must be a nonnegative integer")


def load_lightgcn_benchmark(
    data_path: Path, dataset_name: str, settings: LightGCNSettings
) -> Benchmark:
    """Reuse the fixed split, ID mapping and sampler without RecBole LightGCN."""
    return load_benchmark(data_path, dataset_name, settings)


def load_checkpoint(
    path: Path, model: LightGCN, benchmark: Benchmark
) -> dict[str, Any]:
    """Restore evaluation weights only after checking mapping, layers and graph."""
    state = torch.load(
        path, map_location=model.user_embedding.weight.device, weights_only=False
    )
    if (
        state["user_tokens"] != benchmark.user_tokens.tolist()
        or state["item_tokens"] != benchmark.item_tokens.tolist()
    ):
        raise ValueError("checkpoint token map differs from benchmark")
    if (
        state["settings"].get("n_layers") != model.n_layers
        or state["settings"].get("embedding_size") != model.user_embedding.embedding_dim
    ):
        raise ValueError("checkpoint LightGCN settings differ from model")
    graph = state["model"]["normalized_graph"].coalesce()
    expected = normalized_bipartite_graph(
        len(benchmark.user_tokens), len(benchmark.item_tokens), benchmark.train
    ).to(model.user_embedding.weight.device)
    current = model.normalized_graph.coalesce()
    if (
        graph.shape != expected.shape
        or not torch.equal(graph.indices(), expected.indices())
        or not torch.equal(graph.values(), expected.values())
        or current.shape != expected.shape
        or not torch.equal(current.indices(), expected.indices())
        or not torch.equal(current.values(), expected.values())
    ):
        raise ValueError("checkpoint training graph differs from benchmark")
    model.load_state_dict(state["model"])
    return state


def objective(
    model: LightGCN,
    interaction: Any,
    settings: LightGCNSettings,
    neighbours: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Mean BPR on final embeddings plus sampled initial-embedding squared L2.

    L2 matches experiment 002: sum of three squared norms / batch size, without
    the 1/2 factor used in the authors' PyTorch implementation. The optional
    similarity term compares final user embeddings and is a research extension.
    """
    users = interaction[model.USER_ID]
    positives = interaction[model.ITEM_ID]
    negatives = interaction[model.NEG_ITEM_ID]
    if users.numel() == 0:
        raise ValueError("objective requires a nonempty batch")
    user_embeddings, item_embeddings = model()
    positive_scores = (user_embeddings[users] * item_embeddings[positives]).sum(dim=1)
    negative_scores = (user_embeddings[users] * item_embeddings[negatives]).sum(dim=1)
    bpr = F.softplus(negative_scores - positive_scores).mean()
    l2 = (
        model.user_embedding(users).square().sum()
        + model.item_embedding(positives).square().sum()
        + model.item_embedding(negatives).square().sum()
    ) / users.numel()
    similarity = bpr.new_zeros(())
    if settings.similarity_weight:
        if neighbours is None:
            raise ValueError("similarity_weight requires neighbours")
        similarity = similarity_penalty(user_embeddings, users, *neighbours)
    return bpr + settings.l2 * l2 + settings.similarity_weight * similarity, {
        "bpr": bpr,
        "l2": l2,
        "similarity": similarity,
    }


def evaluate(
    model: LightGCN,
    benchmark: Benchmark,
    *,
    split: str,
    settings: LightGCNSettings,
    output_path: Path | None = None,
) -> dict[str, float]:
    """Mean over all held-out users; test masks both training and validation."""
    if split not in ("valid", "test"):
        raise ValueError("split must be valid or test")
    relevant = benchmark.valid if split == "valid" else benchmark.test
    users = sorted(relevant)
    model.eval()
    totals: dict[str, float] = {}
    handle = output_path.open("w", encoding="utf-8") if output_path else None
    try:
        with torch.no_grad():
            user_embeddings, item_embeddings = model()
            for start in range(0, len(users), settings.eval_batch_size):
                batch = users[start : start + settings.eval_batch_size]
                embeddings = user_embeddings[
                    torch.tensor(batch, device=settings.device)
                ]
                scores = (embeddings @ item_embeddings.T).cpu().numpy()
                for user, row in zip(batch, scores, strict=True):
                    excluded = set(benchmark.train.get(user, set()))
                    if split == "test":
                        excluded.update(benchmark.valid.get(user, set()))
                    if excluded & relevant[user]:
                        raise ValueError("relevant items overlap excluded history")
                    ranked = rank_candidates(
                        row, excluded, user=user, seed=settings.seed, k=20
                    )
                    metrics = user_metrics(ranked, relevant[user])
                    for key, value in metrics.items():
                        totals[key] = totals.get(key, 0) + value
                    if handle:
                        handle.write(
                            json.dumps(
                                {
                                    "user_id": str(benchmark.user_tokens[user]),
                                    "top_items": [
                                        str(benchmark.item_tokens[i]) for i in ranked
                                    ],
                                    "relevant_items": [
                                        str(benchmark.item_tokens[i])
                                        for i in sorted(relevant[user])
                                    ],
                                    "metrics": metrics,
                                }
                            )
                            + "\n"
                        )
    finally:
        if handle:
            handle.close()
    if not users:
        raise ValueError("evaluation requires held-out users")
    return {f"{split}/{key}": value / len(users) for key, value in totals.items()}


def train_lightgcn(
    data_path: Path,
    dataset_name: str,
    output_dir: Path,
    *,
    settings: LightGCNSettings,
    neighbours: tuple[np.ndarray, np.ndarray] | None = None,
    on_epoch: Callable[[Mapping[str, float]], None] | None = None,
    benchmark: Benchmark | None = None,
    max_seconds: float | None = None,
    evaluate_test: bool = True,
) -> dict[str, Any]:
    """Train once, select on validation NDCG@10, then evaluate the best model.

    This function must be invoked only within an approved training budget.
    Caller owns provenance, tracking, and a unique output directory.
    """
    benchmark = benchmark or load_lightgcn_benchmark(data_path, dataset_name, settings)
    seed_everything(settings.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = LightGCN(
        len(benchmark.user_tokens),
        len(benchmark.item_tokens),
        benchmark.train,
        embedding_size=settings.embedding_size,
        n_layers=settings.n_layers,
    ).to(settings.device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, weight_decay=0
    )
    neighbour_tensors: tuple[torch.Tensor, torch.Tensor] | None = None
    if neighbours is not None:
        indices, weights = validate_neighbours(*neighbours, model.n_users)
        neighbour_tensors = indices.to(settings.device), weights.to(settings.device)
    if settings.similarity_weight and neighbour_tensors is None:
        raise ValueError("similarity_weight requires neighbours")
    best_score, best_epoch, stale = -float("inf"), 0, 0
    checkpoint = output_dir / "best.pt"
    started = monotonic()
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")

    def check_budget():
        if max_seconds is not None and monotonic() - started >= max_seconds:
            raise TimeoutError("training wall-time budget exhausted")

    with (output_dir / "epochs.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, settings.epochs + 1):
            check_budget()
            model.train()
            totals: dict[str, float] = dict.fromkeys(
                ("loss", "bpr", "l2", "similarity"), 0.0
            )
            count = 0
            for interaction in benchmark.train_loader:
                check_budget()
                interaction = interaction.to(settings.device)
                optimizer.zero_grad(set_to_none=True)
                loss, terms = objective(model, interaction, settings, neighbour_tensors)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite training loss")
                loss.backward()
                optimizer.step()
                check_budget()
                size = len(interaction)
                count += size
                for key, value in {"loss": loss, **terms}.items():
                    totals[key] += value.detach().item() * size
            if not count:
                raise ValueError("training loader produced no interactions")
            metrics = evaluate(model, benchmark, split="valid", settings=settings)
            with torch.no_grad():
                final_users, _ = model()
                active_users = final_users[sorted(benchmark.train)]
                mean_norm = active_users.norm(dim=1).mean().item()
                dispersion = (
                    (active_users - active_users.mean(dim=0))
                    .square()
                    .sum(dim=1)
                    .mean()
                    .item()
                )
            record = {
                "epoch": epoch,
                "elapsed_seconds": monotonic() - started,
                **{f"train/{key}": value / count for key, value in totals.items()},
                **metrics,
                "train/weighted_similarity": settings.similarity_weight
                * totals["similarity"]
                / count,
                "diagnostic/final_user_mean_norm": mean_norm,
                "diagnostic/final_user_dispersion": dispersion,
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
            if on_epoch:
                on_epoch(record)
            score = metrics["valid/ndcg@10"]
            if score > best_score:
                best_score, best_epoch, stale = score, epoch, 0
                save_checkpoint(
                    checkpoint,
                    model,
                    optimizer,
                    epoch=epoch,
                    settings=settings,
                    benchmark=benchmark,
                    best_score=score,
                )
            else:
                stale += 1
            if stale >= settings.patience:
                break
    load_checkpoint(checkpoint, model, benchmark)
    metrics = {}
    for split in ("valid", "test") if evaluate_test else ("valid",):
        metrics.update(
            evaluate(
                model,
                benchmark,
                split=split,
                settings=settings,
                output_path=output_dir / f"{split}-topk.jsonl",
            )
        )
    result = {
        "metrics": metrics,
        "best_epoch": best_epoch,
        "epochs_completed": epoch,
        "checkpoint": str(checkpoint),
        "elapsed_seconds": monotonic() - started,
    }
    (output_dir / "ranking.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result
