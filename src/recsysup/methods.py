"""Registry of trainable methods: model class, native RecBole base and data view."""

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Method:
    model: str  # "module:Class"
    base: str  # native RecBole model whose defaults the view merges
    view: str  # "interactions" | "sequences"
    sequential: bool


METHODS: dict[str, Method] = {
    "mf": Method("recsysup.models.profile:ProfileBPR", "BPR", "interactions", False),
    "lightgcn": Method(
        "recsysup.models.profile:ProfileLightGCN", "LightGCN", "interactions", False
    ),
    "sasrec": Method(
        "recsysup.models.sequential:NeighbourSASRec", "SASRec", "sequences", True
    ),
    "gru4rec": Method(
        "recsysup.models.sequential:NeighbourGRU4Rec", "GRU4Rec", "sequences", True
    ),
}


def model_class(method: Method) -> type:
    module, _, name = method.model.partition(":")
    return getattr(importlib.import_module(module), name)
