"""Fixed chronological SASRec protocol with full-ranking evaluation."""

import json
import random
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from recsysup.models.sasrec import SASRec
from recsysup.training.ranking import (
    rank_candidates,
    seed_everything,
    similarity_penalty,
    user_metrics,
    validate_neighbours,
)


@dataclass(frozen=True)
class SASRecSettings:
    seed: int = 0
    embedding_size: int = 64
    max_length: int = 50
    n_blocks: int = 2
    n_heads: int = 2
    dropout: float = 0.2
    learning_rate: float = 0.001
    l2: float = 1e-5
    similarity_weight: float = 0.0
    batch_size: int = 256
    eval_batch_size: int = 128
    epochs: int = 200
    patience: int = 10
    device: str = "cpu"

    def __post_init__(self):
        for name in (
            "embedding_size",
            "max_length",
            "n_blocks",
            "n_heads",
            "batch_size",
            "eval_batch_size",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(self.seed, int)
            or isinstance(self.seed, bool)
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        if (
            not isinstance(self.epochs, int)
            or not 1 <= self.epochs <= 200
            or self.patience != 10
        ):
            raise ValueError("protocol requires epochs in [1, 200] and patience 10")
        if self.embedding_size % self.n_heads or not 0 <= self.dropout < 1:
            raise ValueError("invalid head count or dropout")
        for name in ("learning_rate", "l2", "similarity_weight"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not self.learning_rate:
            raise ValueError("learning_rate must be positive")


VARIANTS = ("sasrec", "sasrec-user", "sasrec-profile", "sasrec-profile-shuffled")


def build_model(benchmark: Any, settings: SASRecSettings, variant: str) -> SASRec:
    if variant not in VARIANTS:
        raise ValueError("unknown SASRec variant")
    seed_everything(settings.seed)
    return SASRec(
        len(benchmark.item_tokens),
        n_users=len(benchmark.user_tokens) if variant != "sasrec" else None,
        embedding_size=settings.embedding_size,
        max_length=settings.max_length,
        n_blocks=settings.n_blocks,
        n_heads=settings.n_heads,
        dropout=settings.dropout,
    ).to(settings.device)


def training_arrays(
    benchmark: Any, max_length: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One latest-L next-item training window per user, including all positions."""
    users = np.array(sorted(benchmark.train), dtype=np.int64)
    sequences = np.zeros((len(users), max_length), dtype=np.int64)
    positives = np.zeros_like(sequences)
    for row, user in enumerate(users):
        history = benchmark.train[int(user)]
        if len(history) < 2:
            raise ValueError("each training history needs at least two items")
        window = history[-(max_length + 1) :]
        sequences[row, -(len(window) - 1) :] = window[:-1]
        positives[row, -(len(window) - 1) :] = window[1:]
    if not len(users):
        raise ValueError("training requires users")
    return users, sequences, positives


def sample_negatives(
    users: np.ndarray,
    positives: np.ndarray,
    train: Mapping[int, list[int]],
    n_items: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Uniform rejection sampling excludes only padding and complete train history."""
    negatives = np.zeros_like(positives)
    for row, user in enumerate(users):
        forbidden = np.asarray(sorted(set(train[int(user)])), dtype=np.int64)
        if len(forbidden) >= n_items - 1:
            raise ValueError("user has no eligible negative items")
        mask = positives[row] != 0
        values = rng.integers(1, n_items, size=int(mask.sum()))
        bad = np.isin(values, forbidden)
        while bad.any():
            values[bad] = rng.integers(1, n_items, size=int(bad.sum()))
            bad = np.isin(values, forbidden)
        negatives[row, mask] = values
    return negatives


def objective(
    model: SASRec,
    batch: Mapping[str, torch.Tensor],
    settings: SASRecSettings,
    neighbours: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Sum positive/negative BCE per real target, plus table L2 and user mean penalty.

    Each table L2 is mean squared row norm: item/user padding rows are excluded;
    every absolute-position row is real. The table terms are summed.
    """
    users, sequences, positives, negatives = (
        batch[k] for k in ("users", "sequences", "positives", "negatives")
    )
    valid = positives.ne(0)
    if not valid.any():
        raise ValueError("objective requires non-padding targets")
    states = model.output_states(sequences, users)[valid]
    positive_scores = (states * model.item_embedding(positives[valid])).sum(-1)
    negative_scores = (states * model.item_embedding(negatives[valid])).sum(-1)
    bce = (F.softplus(-positive_scores) + F.softplus(negative_scores)).mean()
    l2 = model.item_embedding.weight[1:].square().sum(-1).mean()
    l2 = l2 + model.position_embedding.weight.square().sum(-1).mean()
    if model.user_embedding is not None:
        l2 = l2 + model.user_embedding.weight[1:].square().sum(-1).mean()
    similarity = bce.new_zeros(())
    if neighbours is not None:
        if model.user_embedding is None:
            raise ValueError("similarity requires static user embeddings")
        similarity = similarity_penalty(model.user_embedding.weight, users, *neighbours)
    elif settings.similarity_weight:
        raise ValueError("similarity_weight requires neighbours")
    return bce + settings.l2 * l2 + settings.similarity_weight * similarity, {
        "bce": bce,
        "l2": l2,
        "similarity": similarity,
    }


def evaluate(
    model: SASRec,
    benchmark: Any,
    *,
    split: str,
    settings: SASRecSettings,
    output_path: Path | None = None,
    check_budget: Callable[[], None] | None = None,
) -> dict[str, float]:
    if split not in ("valid", "test"):
        raise ValueError("split must be valid or test")
    relevant = benchmark.valid if split == "valid" else benchmark.test
    users = sorted(relevant)
    if not users:
        raise ValueError("evaluation requires held-out users")
    totals: dict[str, float] = {}
    model.eval()
    handle = output_path.open("w", encoding="utf-8") if output_path else None
    try:
        with torch.no_grad():
            candidates = torch.arange(
                len(benchmark.item_tokens), device=settings.device
            )
            for start in range(0, len(users), settings.eval_batch_size):
                if check_budget:
                    check_budget()
                batch = users[start : start + settings.eval_batch_size]
                sequences = np.zeros((len(batch), settings.max_length), dtype=np.int64)
                exclusions = []
                for row, user in enumerate(batch):
                    history = list(benchmark.train[user])
                    if split == "test":
                        history.append(benchmark.valid[user])
                    exclusions.append(set(history))
                    history = history[-settings.max_length :]
                    sequences[row, -len(history) :] = history
                scores = (
                    model.score(
                        torch.as_tensor(sequences, device=settings.device),
                        candidates,
                        torch.tensor(batch, device=settings.device),
                    )
                    .cpu()
                    .numpy()
                )
                for user, row, excluded in zip(batch, scores, exclusions, strict=True):
                    item = relevant[user]
                    if item in excluded:
                        raise ValueError("held-out label overlaps evaluation context")
                    ranked = rank_candidates(
                        row, excluded, user=user, seed=settings.seed, k=20
                    )
                    metrics = user_metrics(ranked, {item})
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
                                        str(benchmark.item_tokens[item])
                                    ],
                                    "metrics": metrics,
                                }
                            )
                            + "\n"
                        )
                if check_budget:
                    check_budget()
    finally:
        if handle:
            handle.close()
    return {f"{split}/{key}": value / len(users) for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    model: SASRec,
    optimizer: torch.optim.Optimizer,
    *,
    benchmark: Any,
    settings: SASRecSettings,
    variant: str,
    epoch: int,
    best_score: float,
    sampler_rng: np.random.Generator,
) -> None:
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "settings": asdict(settings),
        "variant": variant,
        "epoch": epoch,
        "best_score": best_score,
        "manifest_sha256": benchmark.manifest_sha256,
        "user_tokens": benchmark.user_tokens.tolist(),
        "item_tokens": benchmark.item_tokens.tolist(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "sampler_rng": sampler_rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(
    path: Path, model: SASRec, benchmark: Any, *, variant: str | None = None
) -> dict[str, Any]:
    """Restore trusted evaluation weights after token-map and manifest validation."""
    state = torch.load(
        path, map_location=model.item_embedding.weight.device, weights_only=False
    )
    if (
        state["user_tokens"] != benchmark.user_tokens.tolist()
        or state["item_tokens"] != benchmark.item_tokens.tolist()
    ):
        raise ValueError("checkpoint token map differs from benchmark")
    if state["manifest_sha256"] != benchmark.manifest_sha256:
        raise ValueError("checkpoint manifest differs from benchmark")
    if variant is not None and state["variant"] != variant:
        raise ValueError("checkpoint variant differs from requested variant")
    architecture = {
        "embedding_size": model.embedding_size,
        "max_length": model.max_length,
        "n_blocks": len(model.blocks),
        "n_heads": model.n_heads,
    }
    if any(state["settings"].get(key) != value for key, value in architecture.items()):
        raise ValueError("checkpoint architecture differs from model")
    model.load_state_dict(state["model"])
    return state


def train_sasrec(
    benchmark: Any,
    output_dir: Path,
    *,
    settings: SASRecSettings,
    variant: str,
    neighbours: tuple[np.ndarray, np.ndarray] | None = None,
    on_epoch: Callable[[Mapping[str, float]], None] | None = None,
    max_seconds: float | None = None,
    evaluate_test: bool = True,
) -> dict[str, Any]:
    """Train once with validation selection; caller authorizes compute and provenance."""
    started = monotonic()
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")

    def check_budget():
        if max_seconds is not None and monotonic() - started >= max_seconds:
            raise TimeoutError("training wall-time budget exhausted")

    is_profile = variant in ("sasrec-profile", "sasrec-profile-shuffled")
    if is_profile != bool(settings.similarity_weight):
        raise ValueError(
            "profile variants require positive similarity_weight; controls require zero"
        )
    if is_profile and neighbours is None:
        raise ValueError("profile variants require neighbours")
    if not is_profile and neighbours is not None:
        raise ValueError("control variants must not receive neighbours")
    model = build_model(benchmark, settings, variant)
    tensors = None
    if neighbours is not None:
        indices, weights = validate_neighbours(*neighbours, len(benchmark.user_tokens))
        tensors = indices.to(settings.device), weights.to(settings.device)
    users, sequences, positives = training_arrays(benchmark, settings.max_length)
    rng = np.random.default_rng(settings.seed)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.learning_rate, betas=(0.9, 0.98)
    )
    # Model creation may consume variant-specific RNG; dropout starts identically.
    seed_everything(settings.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "best.pt"
    best_score, best_epoch, stale = -float("inf"), 0, 0
    with (output_dir / "epochs.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, settings.epochs + 1):
            check_budget()
            model.train()
            totals: dict[str, float] = dict.fromkeys(
                ("loss", "bce", "l2", "similarity"), 0.0
            )
            count = 0
            order = rng.permutation(len(users))
            for start in range(0, len(users), settings.batch_size):
                check_budget()
                rows = order[start : start + settings.batch_size]
                negative = sample_negatives(
                    users[rows],
                    positives[rows],
                    benchmark.train,
                    len(benchmark.item_tokens),
                    rng,
                )
                batch = {
                    key: torch.as_tensor(value, device=settings.device)
                    for key, value in {
                        "users": users[rows],
                        "sequences": sequences[rows],
                        "positives": positives[rows],
                        "negatives": negative,
                    }.items()
                }
                optimizer.zero_grad(set_to_none=True)
                loss, terms = objective(model, batch, settings, tensors)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite training loss")
                loss.backward()
                optimizer.step()
                check_budget()
                size = int(np.count_nonzero(positives[rows]))
                count += size
                for key, value in {"loss": loss, **terms}.items():
                    totals[key] += value.detach().item() * size
            metrics = evaluate(
                model,
                benchmark,
                split="valid",
                settings=settings,
                check_budget=check_budget,
            )
            mean_norm, dispersion = 0.0, 0.0
            if model.user_embedding is not None:
                with torch.no_grad():
                    vectors = model.user_embedding.weight[
                        torch.as_tensor(users, device=settings.device)
                    ]
                    mean_norm = vectors.norm(dim=1).mean().item()
                    dispersion = (
                        (vectors - vectors.mean(0)).square().sum(1).mean().item()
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
                    benchmark=benchmark,
                    settings=settings,
                    variant=variant,
                    epoch=epoch,
                    best_score=score,
                    sampler_rng=rng,
                )
            else:
                stale += 1
            if stale >= settings.patience:
                break
    check_budget()
    load_checkpoint(checkpoint, model, benchmark, variant=variant)
    metrics = {}
    for split in ("valid", "test") if evaluate_test else ("valid",):
        metrics.update(
            evaluate(
                model,
                benchmark,
                split=split,
                settings=settings,
                output_path=output_dir / f"{split}-topk.jsonl",
                check_budget=check_budget,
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
