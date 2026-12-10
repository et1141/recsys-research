"""Strict profile specs: validation and the canonical (hashable) form."""

import inspect
import json
import math
import re
import tomllib
from functools import cache
from pathlib import Path

from recsysup.core import SpecError, check_keys
from recsysup.profiles.aggregate import USER_NOUL, WINDOW_NOUL
from recsysup.profiles.text import TEXT_ENCODERS

FEATURES_DIR = Path(__file__).resolve().parents[3] / "configs" / "features"
GRAPH_DEFAULTS = {"k": 20, "min_similarity": None, "weighting": "similarity"}
GRAPH_TRANSFORMS = ("none", "center", "abtt3")


@cache
def feature_types() -> dict[str, str]:
    """Feature id -> question type, from the definition files in configs/features."""
    noul = json.loads((FEATURES_DIR / "noul30.json").read_text(encoding="utf-8"))
    mixed = json.loads((FEATURES_DIR / "mixed18.json").read_text(encoding="utf-8"))
    types = {f["id"]: "noul" for f in noul}
    for f in mixed["features"]:
        if f["id"] in types:
            raise ValueError(f"feature id {f['id']} is defined twice")
        types[f["id"]] = f["question"]["type"]
    return types


@cache
def feature_groups() -> dict[str, tuple[str, ...]]:
    with (FEATURES_DIR / "groups.toml").open("rb") as f:
        return {name: tuple(ids) for name, ids in tomllib.load(f).items()}


def _number(where: str, value, low: float, high: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise SpecError(f"{where} must be a finite number")
    if not low <= value <= high:
        raise SpecError(f"{where} must be in [{low}, {high}]")
    return float(value)


def _choose(where: str, value, options) -> str:
    if value not in options:
        raise SpecError(f"{where} must be one of {sorted(options)}")
    return value


def _aggregation(where: str, kind: str, raw: dict) -> dict:
    if kind == "noul":
        params = {"tau": 0.5, "temperature": 1.0}
        check_keys(where, raw, {"window", "user"}, set(params))
        user = _choose(f"{where}.user", raw["user"], USER_NOUL)
        result = {
            "window": _choose(f"{where}.window", raw["window"], WINDOW_NOUL),
            "user": user,
        }
        # Only parameters the aggregator uses enter the canonical form.
        used = set(inspect.signature(USER_NOUL[user]).parameters) - {"s"}
        if unused := set(raw) & set(params) - used:
            raise SpecError(f"{where}: {sorted(unused)} unused by user={user}")
        if "tau" in used:
            result["tau"] = _number(f"{where}.tau", raw.get("tau", 0.5), 0, 1)
        if "temperature" in used:
            t = raw.get("temperature", 1.0)
            result["temperature"] = _number(f"{where}.temperature", t, 1e-6, 1e6)
        return result
    gate = {"unknown_gate"} if kind == "choice" else set()
    check_keys(where, raw, gate, {"window", "user"} | gate)
    result = {
        "window": _choose(f"{where}.window", raw.get("window", "mean"), {"mean"}),
        "user": _choose(
            f"{where}.user", raw.get("user", "distribution_mean"), {"distribution_mean"}
        ),
    }
    if gate:
        if type(raw["unknown_gate"]) is not bool:
            raise SpecError(f"{where}.unknown_gate must be a boolean")
        result["unknown_gate"] = raw["unknown_gate"]
    return result


def _graph(where: str, raw: dict) -> dict:
    check_keys(where, raw, set(), {*GRAPH_DEFAULTS, "transform", "csls"})
    graph = {**GRAPH_DEFAULTS, **{k: v for k, v in raw.items() if k in GRAPH_DEFAULTS}}
    k, threshold = graph["k"], graph["min_similarity"]
    if k is not None and (type(k) is not int or k < 1):
        raise SpecError(f"{where}.k must be a positive integer or null")
    if threshold is not None:
        graph["min_similarity"] = _number(f"{where}.min_similarity", threshold, 0, 1)
    if k is None and threshold is None:
        raise SpecError(f"{where} needs k or min_similarity")
    _choose(
        f"{where}.weighting",
        graph["weighting"],
        {"similarity", "uniform", "idf_similarity"},
    )
    transform = _choose(
        f"{where}.transform", raw.get("transform", "none"), GRAPH_TRANSFORMS
    )
    if transform != "none":
        graph["transform"] = transform
    csls = raw.get("csls", False)
    if type(csls) is not bool:
        raise SpecError(f"{where}.csls must be a boolean")
    if csls:
        graph["csls"] = True
    return graph


def expand_features(where: str, raw) -> list[str]:
    """Sorted feature ids of a list of ids and ``group:<name>`` entries."""
    if not isinstance(raw, list) or not raw:
        raise SpecError(f"{where} must be a nonempty list")
    ids = []
    for entry in raw:
        if isinstance(entry, str) and entry.startswith("group:"):
            if entry[6:] not in feature_groups():
                raise SpecError(f"{where}: unknown group {entry}")
            ids.extend(feature_groups()[entry[6:]])
        elif entry in feature_types():
            ids.append(entry)
        else:
            raise SpecError(f"{where}: unknown feature {entry!r}")
    if len(set(ids)) != len(ids):
        raise SpecError(f"{where} lists a feature twice")
    return sorted(ids)


def parse_profile(name: str, raw: dict) -> dict:
    """Validate a ``[profiles.<name>]`` table and return its canonical form.

    Defaults are filled in, so equal profiles have equal canonical forms. The
    name is not part of the canonical form.
    """
    where = f"profiles.{name}"
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise SpecError(f"{where}: invalid profile name")
    if not isinstance(raw, dict):
        raise SpecError(f"{where} must be a table")
    source = _choose(f"{where}.source", raw.get("source"), {"features", *TEXT_ENCODERS})
    required = {"source"}
    if source == "features":
        required |= {"features", "table", "aggregation", "similarity"}
    check_keys(where, raw, required, {"similarity", "unit_dedup", "graph"})
    profile = {"source": source}
    if source == "features":
        profile["features"] = expand_features(f"{where}.features", raw["features"])
        types = {feature_types()[f] for f in profile["features"]}
        if not isinstance(raw["table"], str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", raw["table"]
        ):
            raise SpecError(f"{where}.table must be a feature table name")
        profile["table"] = raw["table"]
        aggregation = raw["aggregation"]
        check_keys(f"{where}.aggregation", aggregation, types, set())
        profile["aggregation"] = {
            kind: _aggregation(f"{where}.aggregation.{kind}", kind, aggregation[kind])
            for kind in sorted(types)
        }
        similarity = {"cosine", "per_type"} - (
            {"per_type"} if "noul" in types else set()
        )
    else:
        similarity = {"cosine"}
    profile["similarity"] = _choose(
        f"{where}.similarity", raw.get("similarity", "cosine"), similarity
    )
    profile["unit_dedup"] = raw.get("unit_dedup", False)
    if type(profile["unit_dedup"]) is not bool:
        raise SpecError(f"{where}.unit_dedup must be a boolean")
    profile["graph"] = _graph(f"{where}.graph", raw.get("graph", {}))
    if (
        profile["graph"].get("transform") is not None
        and profile["similarity"] != "cosine"
    ):
        raise SpecError(f"{where}.graph.transform requires similarity='cosine'")
    # The shuffle control is the derived name ``<name>+shuffle`` (recsysup.spec).
    profile["shuffle"] = False
    return profile
