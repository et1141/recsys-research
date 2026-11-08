"""Fixed-split RecBole BPR with independently evaluated full ranking.

Internal IDs include RecBole's padding ID 0. Neighbour arrays use this same
mapping; zero-weight rows have no similarity term. No training starts on import.
"""

import csv
import json
import os
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Any, cast

import numpy as np
import torch

from recsysup.recbole_compat import apply_numpy2_compat


@dataclass(frozen=True)
class BPRSettings:
    seed: int = 0
    embedding_size: int = 64
    learning_rate: float = 0.001
    l2: float = 0.0001
    similarity_weight: float = 0.0
    train_batch_size: int = 1024
    eval_batch_size: int = 128  # users, unlike RecBole's score-count setting
    epochs: int = 300
    patience: int = 10
    device: str = "cpu"

    def __post_init__(self):
        for name in ("embedding_size", "train_batch_size", "eval_batch_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 1 <= self.epochs <= 300 or self.patience != 10:
            raise ValueError("protocol requires epochs in [1, 300] and patience 10")
        for name in ("learning_rate", "l2", "similarity_weight"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate == 0 or self.seed < 0:
            raise ValueError("learning_rate must be positive and seed nonnegative")


@dataclass
class Benchmark:
    config: Any
    dataset: Any
    train_loader: Any
    valid_loader: Any
    test_loader: Any
    train: dict[int, set[int]]
    valid: dict[int, set[int]]
    test: dict[int, set[int]]

    @property
    def user_tokens(self) -> np.ndarray:
        return self.dataset.field2id_token["user_id"]

    @property
    def item_tokens(self) -> np.ndarray:
        return self.dataset.field2id_token["item_id"]


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def load_benchmark(
    data_path: Path, dataset_name: str, settings: BPRSettings
) -> Benchmark:
    """Load `<data_path>/<dataset_name>.{train,valid,test}.inter` unchanged.

    RecBole still remaps token IDs once, across all three files. The exported
    token arrays are the authoritative map, including validation/test-only items.
    """
    apply_numpy2_compat()
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation

    seed_everything(settings.seed)
    raw_splits = []
    for split in ("train", "valid", "test"):
        with (data_path / f"{dataset_name}.{split}.inter").open(
            encoding="utf-8", newline=""
        ) as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            pairs = [(r["user_id:token"], r["item_id:token"]) for r in reader]
        if not pairs or len(set(pairs)) != len(pairs):
            raise ValueError(f"{split} must contain unique, nonempty interactions")
        raw_splits.append(pairs)
    if sum(map(len, raw_splits)) != len(set().union(*map(set, raw_splits))):
        raise ValueError("user-item pairs overlap between splits")
    user_sets = [{u for u, _ in pairs} for pairs in raw_splits]
    if not user_sets[0] == user_sets[1] == user_sets[2]:
        raise ValueError("protocol requires every user in train, validation and test")
    config = Config(
        model="BPR",
        dataset=dataset_name,
        config_dict={
            "data_path": str(data_path.resolve().parent),
            "benchmark_filename": ["train", "valid", "test"],
            "load_col": {"inter": ["user_id", "item_id"]},
            "filter_inter_by_user_or_item": False,
            "user_inter_num_interval": "[0,inf)",
            "item_inter_num_interval": "[0,inf)",
            "embedding_size": settings.embedding_size,
            "seed": settings.seed,
            "reproducibility": True,
            "use_gpu": settings.device.startswith("cuda"),
            "gpu_id": settings.device.split(":")[-1] if ":" in settings.device else "0",
            "train_batch_size": settings.train_batch_size,
            "eval_batch_size": settings.eval_batch_size,
            "worker": 0,
            "train_neg_sample_args": {
                "distribution": "uniform",
                "sample_num": 1,
                "alpha": 1.0,
                "dynamic": False,
                "candidate_num": 0,
            },
            "eval_args": {"mode": "full", "order": "TO", "group_by": "user"},
            "metrics": ["NDCG", "Recall", "Hit", "MRR"],
            "topk": [5, 10, 20],
            "valid_metric": "NDCG@10",
            "save_dataset": False,
            "save_dataloaders": False,
            "show_progress": False,
            "log_wandb": False,
        },
    )
    dataset = create_dataset(config)
    train_loader, valid_loader, test_loader = cast(
        tuple[Any, Any, Any], data_preparation(config, dataset)
    )
    loaders = (train_loader, valid_loader, test_loader)
    mapped = []
    for expected, loader in zip(raw_splits, loaders, strict=True):
        feat = loader.dataset.inter_feat
        pairs = list(
            zip(feat["user_id"].tolist(), feat["item_id"].tolist(), strict=True)
        )
        decoded = {
            (str(dataset.id2token("user_id", u)), str(dataset.id2token("item_id", i)))
            for u, i in pairs
        }
        if decoded != set(expected) or len(pairs) != len(expected):
            raise ValueError("RecBole changed the fixed benchmark interactions")
        by_user: dict[int, set[int]] = {}
        for user, item in pairs:
            by_user.setdefault(user, set()).add(item)
        mapped.append(by_user)
    return Benchmark(config, dataset, *loaders, *mapped)


def validate_neighbours(
    indices: np.ndarray, weights: np.ndarray, n_users: int
) -> tuple[torch.Tensor, torch.Tensor]:
    indices, weights = np.asarray(indices), np.asarray(weights)
    if (
        indices.ndim != 2
        or indices.shape != weights.shape
        or indices.shape[0] != n_users
    ):
        raise ValueError(
            "neighbours must be equally shaped [n_users, n_neighbours] arrays"
        )
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("neighbour indices must be integers")
    if np.any(indices < 0) or np.any(indices >= n_users):
        raise ValueError("neighbour index outside user map")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("neighbour weights must be finite and nonnegative")
    sums = weights.sum(axis=1)
    if not np.all(np.isclose(sums, 0) | np.isclose(sums, 1)):
        raise ValueError("neighbour rows must sum to zero or one")
    if sums[0] != 0 or np.any(weights[indices == 0] != 0):
        raise ValueError("padding cannot be a weighted user or neighbour")
    if np.any(weights[indices == np.arange(n_users)[:, None]] != 0):
        raise ValueError("self-neighbours must have zero weight")
    return torch.as_tensor(indices, dtype=torch.long), torch.as_tensor(
        weights, dtype=torch.float32
    )


def similarity_penalty(
    user_embeddings: torch.Tensor,
    users: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Mean squared distance for unique profiled batch users, with full gradients.

    The weighted mean remains in the graph, so neighbours also receive gradients.
    Zero rows are excluded rather than shrinking users without profiles to zero.
    """
    users = users.unique()
    users = users[weights[users].sum(dim=1) > 0]
    if users.numel() == 0:
        return user_embeddings.sum() * 0
    means = (user_embeddings[indices[users]] * weights[users, :, None]).sum(dim=1)
    return (user_embeddings[users] - means).square().sum(dim=1).mean()


def objective(
    model: Any,
    interaction: Any,
    settings: BPRSettings,
    neighbours: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """BPR mean + l2 * mean(||u||²+||i+||²+||i-||²) + similarity term."""
    users = interaction[model.USER_ID]
    positives = interaction[model.ITEM_ID]
    negatives = interaction[model.NEG_ITEM_ID]
    bpr = model.calculate_loss(interaction)
    l2 = (
        model.user_embedding(users).square().sum()
        + model.item_embedding(positives).square().sum()
        + model.item_embedding(negatives).square().sum()
    ) / users.numel()
    similarity = bpr.new_zeros(())
    if neighbours is not None:
        similarity = similarity_penalty(model.user_embedding.weight, users, *neighbours)
    elif settings.similarity_weight:
        raise ValueError("similarity_weight requires neighbours")
    return bpr + settings.l2 * l2 + settings.similarity_weight * similarity, {
        "bpr": bpr,
        "l2": l2,
        "similarity": similarity,
    }


def rank_candidates(
    scores: np.ndarray, excluded: set[int], *, user: int, seed: int, k: int
) -> list[int]:
    """Exact descending scores; seeded random ordering affects only exact ties."""
    scores = np.asarray(scores)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("scores must be a finite one-dimensional vector")
    if k <= 0:
        raise ValueError("ranking cutoff must be positive")
    mask = np.ones(len(scores), dtype=bool)
    mask[0] = False
    if excluded:
        mask[np.fromiter(excluded, dtype=np.int64)] = False
    candidates = np.flatnonzero(mask)
    if not len(candidates):
        return []
    rng = np.random.default_rng(np.random.SeedSequence([seed, user]))
    tie_keys = rng.random(len(scores))
    if len(candidates) > k:
        candidate_scores = scores[candidates]
        threshold = np.partition(candidate_scores, len(candidates) - k)[-k]
        # Include every exact tie at the boundary before seeded tie-breaking.
        candidates = candidates[candidate_scores >= threshold]
    order = np.lexsort((tie_keys[candidates], -scores[candidates]))
    return candidates[order[:k]].tolist()


def user_metrics(
    ranked: Sequence[int], relevant: set[int], ks: Sequence[int] = (5, 10, 20)
) -> dict[str, float]:
    if not relevant or len(set(ranked)) != len(ranked):
        raise ValueError("metrics require nonempty relevance and unique ranked items")
    result = {}
    for k in ks:
        if k <= 0:
            raise ValueError("metric cutoffs must be positive")
        hits = [rank for rank, item in enumerate(ranked[:k], 1) if item in relevant]
        dcg = sum(1 / np.log2(rank + 1) for rank in hits)
        ideal = sum(
            1 / np.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1)
        )
        result.update(
            {
                f"ndcg@{k}": float(dcg / ideal),
                f"recall@{k}": len(hits) / len(relevant),
                f"hitrate@{k}": float(bool(hits)),
                f"mrr@{k}": 1 / hits[0] if hits else 0.0,
            }
        )
    return result


def evaluate(
    model: Any,
    benchmark: Benchmark,
    *,
    split: str,
    settings: BPRSettings,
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
            for start in range(0, len(users), settings.eval_batch_size):
                batch = users[start : start + settings.eval_batch_size]
                embeddings = model.user_embedding(
                    torch.tensor(batch, device=settings.device)
                )
                scores = (embeddings @ model.item_embedding.weight.T).cpu().numpy()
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


def save_checkpoint(
    path: Path,
    model: Any,
    optimizer: torch.optim.Optimizer,
    *,
    epoch: int,
    settings: BPRSettings,
    benchmark: Benchmark,
    best_score: float,
) -> None:
    """Save training state and ID maps; loading restores weights for evaluation."""
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_score": best_score,
        "settings": asdict(settings),
        "user_tokens": benchmark.user_tokens.tolist(),
        "item_tokens": benchmark.item_tokens.tolist(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, model: Any, benchmark: Benchmark) -> dict[str, Any]:
    """Load a trusted local checkpoint, rejecting a different user/item mapping.

    This is evaluation restoration, not an exact training-resume interface.
    """
    state = torch.load(
        path, map_location=model.user_embedding.weight.device, weights_only=False
    )
    if (
        state["user_tokens"] != benchmark.user_tokens.tolist()
        or state["item_tokens"] != benchmark.item_tokens.tolist()
    ):
        raise ValueError("checkpoint token map differs from benchmark")
    model.load_state_dict(state["model"])
    return state


def train_bpr(
    data_path: Path,
    dataset_name: str,
    output_dir: Path,
    *,
    settings: BPRSettings,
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
    apply_numpy2_compat()
    from recbole.model.general_recommender.bpr import BPR

    benchmark = benchmark or load_benchmark(data_path, dataset_name, settings)
    seed_everything(settings.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = BPR(benchmark.config, benchmark.dataset).to(settings.device)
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
            metrics = evaluate(model, benchmark, split="valid", settings=settings)
            record = {
                "epoch": epoch,
                "elapsed_seconds": monotonic() - started,
                **{f"train/{key}": value / count for key, value in totals.items()},
                **metrics,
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
