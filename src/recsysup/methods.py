"""Registry of trainable methods: model class, native RecBole base, data view
and the extra (non-RecBole) config keys the model reads, with defaults."""

import importlib
import importlib.util
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import yaml

# Sequential penalty modes; each is its own variant (``<method>-<mode>+<profile>``).
NEIGHBOUR_MODES = ("query", "query-mean", "target")


@dataclass(frozen=True)
class Method:
    model: str  # "module:Class"
    base: str  # native RecBole model whose defaults the view merges
    view: str  # "interactions" | "sequences"
    extras: dict = field(default_factory=dict)  # key -> default (None: no default)


METHODS: dict[str, Method] = {
    "mf": Method(
        "recsysup.models.profile:ProfileBPR",
        "BPR",
        "interactions",
        {"similarity_weight": 0.0, "l2": 0.0, "penalty_weighting": None},
    ),
    "lightgcn": Method(
        "recsysup.models.profile:ProfileLightGCN",
        "LightGCN",
        "interactions",
        {"similarity_weight": 0.0},
    ),
    "sasrec": Method(
        "recsysup.models.sequential:NeighbourSASRec",
        "SASRec",
        "sequences",
        {"similarity_weight": 0.0, "neighbour_mode": None, "MAX_ITEM_LIST_LENGTH": 50},
    ),
    "gru4rec": Method(
        "recsysup.models.sequential:NeighbourGRU4Rec",
        "GRU4Rec",
        "sequences",
        {"similarity_weight": 0.0, "neighbour_mode": None, "MAX_ITEM_LIST_LENGTH": 50},
    ),
}


def model_class(method: Method) -> type:
    module, _, name = method.model.partition(":")
    return getattr(importlib.import_module(module), name)


@cache
def recbole_keys(name: str) -> frozenset[str]:
    """Top-level keys of a RecBole properties file: "overall" or "model/<Base>"."""
    package = Path(importlib.util.find_spec("recbole").origin).parent
    path = package / "properties" / f"{name}.yaml"
    return frozenset(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
