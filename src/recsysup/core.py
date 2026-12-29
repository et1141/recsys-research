"""Records shared by datasets, views, profiles, models and runs.

The pipeline has two stages. Stage 1 trains on TRAIN and evaluates VALID for
early stopping and selection. Stage 2 refits a selected configuration on
TRAIN+VALID for a fixed number of epochs and evaluates TEST once. Every
consumer reads the stage through ``StageData`` so no module can mix them up.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

STAGES = (1, 2)

# One evaluation protocol for every method. Views force these RecBole keys after
# merging a model's native defaults, so a method can never change them.
PROTOCOL: dict[str, Any] = {
    "metrics": ["NDCG", "Recall", "Hit", "MRR"],
    "topk": [5, 10, 20],
    "valid_metric": "NDCG@10",
    "metric_decimal_place": 12,
    "eval_step": 1,
    "stopping_step": 10,
    "train_neg_sample_args": {"distribution": "uniform", "sample_num": 1},
    "loss_type": "BPR",
}
# Protocol keys that a spec may change; the value is then part of the cell id.
OVERRIDABLE = {"stopping_step"}
SELECTION_METRIC = "ndcg@10"


class SpecError(ValueError):
    """A spec, profile, parameter or selection is invalid (a user error)."""


def check_keys(where: str, table: Any, required=(), optional=()) -> None:
    if not isinstance(table, dict):
        raise SpecError(f"{where} must be a table")
    if missing := set(required) - set(table):
        raise SpecError(f"{where} misses keys {sorted(missing)}")
    if unknown := set(table) - set(required) - set(optional):
        raise SpecError(f"unknown keys in {where}: {sorted(unknown)}")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def stable_hash(value: Any, length: int = 64) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()[:length]


@dataclass(frozen=True)
class Row:
    """One interaction; ``review_id`` is the 0-based line of the raw file."""

    user: str
    item: str
    time: int
    review_id: str


@dataclass(frozen=True)
class StageData:
    """Training rows and evaluation targets of one stage.

    ``train`` is grouped by user, each user's rows in protocol order. The
    evaluation mask of a user is exactly the items of that user's ``train`` rows.
    ``items`` is the catalogue of the whole split (train, valid and test items),
    identical in both stages, so full-sort ranking always covers the same items.
    """

    dataset: str
    manifest_sha256: str
    stage: int
    train: tuple[Row, ...]
    eval_split: str  # "valid" in stage 1, "test" in stage 2
    targets: tuple[Row, ...]
    items: tuple[str, ...]


@dataclass(frozen=True)
class Split:
    dataset: str
    manifest_sha256: str
    train: tuple[Row, ...]
    valid: tuple[Row, ...]
    test: tuple[Row, ...]

    def stage(self, stage: int) -> StageData:
        items = tuple(sorted({r.item for r in (*self.train, *self.valid, *self.test)}))
        if stage == 1:
            return StageData(
                self.dataset,
                self.manifest_sha256,
                1,
                self.train,
                "valid",
                self.valid,
                items,
            )
        if stage == 2:
            by_user: dict[str, list[Row]] = {}
            for row in (*self.train, *self.valid):
                by_user.setdefault(row.user, []).append(row)
            # Within a user, TRAIN precedes VALID in protocol order.
            train = tuple(row for user in sorted(by_user) for row in by_user[user])
            return StageData(
                self.dataset, self.manifest_sha256, 2, train, "test", self.test, items
            )
        raise ValueError(f"stage must be one of {STAGES}")


@dataclass(frozen=True)
class Graph:
    """User neighbour graph in padded dense form, rows aligned to ``user_tokens``.

    ``indices[u, j]`` is a row position; entries with zero weight are padding.
    Each row's weights sum to 1 (user with neighbours) or 0 (no neighbours).
    No self edges.
    """

    user_tokens: np.ndarray
    indices: np.ndarray
    weights: np.ndarray
    info: dict

    def aligned(self, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Reindex to a model's internal ids; ``tokens[0]`` is PAD (no edges).

        The graph must cover exactly the model's users.
        """
        if len(tokens) == 0 or str(tokens[0]) != "[PAD]":
            raise ValueError("tokens[0] must be the RecBole [PAD] token")
        model = [str(token) for token in tokens[1:]]
        if sorted(model) != sorted(str(token) for token in self.user_tokens):
            raise ValueError("graph users differ from the model's users")
        position = {token: i + 1 for i, token in enumerate(model)}
        ids = np.array([position[str(token)] for token in self.user_tokens])
        indices = np.zeros((len(tokens), self.indices.shape[1]), dtype=np.int64)
        weights = np.zeros(indices.shape, dtype=np.float32)
        indices[ids] = np.where(self.weights > 0, ids[self.indices], 0)
        weights[ids] = self.weights
        return indices, weights
