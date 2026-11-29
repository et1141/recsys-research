"""Fixed-split RecBole data loading and thin model execution adapters.

Internal IDs include RecBole's padding ID 0. Neighbour arrays use this same
mapping; zero-weight rows have no similarity term. No training starts on import.
"""

import csv
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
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
    apply_numpy2_compat()
    from recbole.utils import init_seed

    init_seed(seed, reproducibility=True)


def load_benchmark(
    data_path: Path,
    dataset_name: str,
    settings: BPRSettings,
    *,
    model_name: str = "BPR",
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
        model=model_name,
        dataset=dataset_name,
        config_dict={
            "data_path": str(data_path.resolve().parent),
            "benchmark_filename": ["train", "valid", "test"],
            "load_col": {"inter": ["user_id", "item_id"]},
            "filter_inter_by_user_or_item": False,
            "user_inter_num_interval": "[0,inf)",
            "item_inter_num_interval": "[0,inf)",
            "embedding_size": settings.embedding_size,
            "n_layers": getattr(settings, "n_layers", 3),
            "learning_rate": settings.learning_rate,
            "epochs": settings.epochs,
            "stopping_step": settings.patience,
            "eval_step": 1,
            "learner": "adam",
            "weight_decay": 0,
            "l2": settings.l2,
            "reg_weight": 2 * settings.l2,
            "require_pow": True,
            "similarity_weight": settings.similarity_weight,
            "metric_decimal_place": 12,
            "checkpoint_dir": str(data_path.resolve() / "unused-checkpoints"),
            "seed": settings.seed,
            "reproducibility": True,
            "use_gpu": settings.device.startswith("cuda"),
            "gpu_id": (
                settings.device.split(":")[-1] if ":" in settings.device else "0"
            )
            if settings.device.startswith("cuda")
            else "",
            "train_batch_size": settings.train_batch_size,
            "eval_batch_size": settings.eval_batch_size
            * (1 + len({i for pairs in raw_splits for _, i in pairs})),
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
    for row_indices, row_weights in zip(indices, weights, strict=True):
        active = row_indices[row_weights > 0]
        if len(np.unique(active)) != len(active):
            raise ValueError("duplicate weighted neighbours")
    return torch.as_tensor(indices, dtype=torch.long), torch.as_tensor(
        weights, dtype=torch.float32
    )


# Public compatibility imports; all live evaluation and fitting use RecBole.
from recsysup.models.profile import ProfileBPR, similarity_penalty
from recsysup.training.engine import evaluate, fit_model, load_checkpoint

__all__ = [
    "BPRSettings",
    "Benchmark",
    "evaluate",
    "load_benchmark",
    "load_checkpoint",
    "seed_everything",
    "similarity_penalty",
    "train_bpr",
    "validate_neighbours",
]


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
    benchmark = benchmark or load_benchmark(data_path, dataset_name, settings)
    seed_everything(settings.seed)
    model = ProfileBPR(benchmark.config, benchmark.train_loader.dataset).to(
        benchmark.config["device"]
    )
    if neighbours is not None:
        model.set_neighbours(*neighbours)
    elif settings.similarity_weight:
        raise ValueError("similarity_weight requires neighbours")
    return fit_model(
        benchmark,
        model,
        output_dir,
        on_epoch=on_epoch,
        max_seconds=max_seconds,
        evaluate_test=evaluate_test,
    )
