"""Strict profile specs and the copied feature definitions."""

import hashlib

import pytest

from recsysup.core import SpecError, stable_hash
from recsysup.profiles.spec import (
    FEATURES_DIR,
    feature_groups,
    feature_types,
    parse_profile,
)

DEFINITION_SHA256 = {
    "noul30.json": "9b0cd4efff7ca52c5de7ae0e8494c85f51a36e902f79d25582e048a023484568",
    "mixed18.json": "a77a954ed59587722cd5238e8d6acd3eacdd8574a2338c9b37c050792f63e2a7",
}


def mixed(**overrides):
    raw = {
        "source": "features",
        "features": ["group:mixed18"],
        "table": "mixed18-v1",
        "aggregation": {"score": {}, "choice": {"unknown_gate": True}},
        "similarity": "per_type",
    }
    return {**raw, **overrides}


def test_definition_files_are_the_cluster_copies():
    for name, digest in DEFINITION_SHA256.items():
        assert hashlib.sha256((FEATURES_DIR / name).read_bytes()).hexdigest() == digest


def test_groups_reference_known_features():
    groups, types = feature_groups(), feature_types()
    sizes = {
        "noul30": 30,
        "holbrook_values5": 5,
        "review_style4": 4,
        "demographics6": 6,
        "lifestyle2": 2,
        "mixed18": 18,
    }
    assert {name: len(ids) for name, ids in groups.items()} == sizes
    assert all(feature in types for ids in groups.values() for feature in ids)
    assert {types[f] for f in groups["noul30"]} == {"noul"}
    assert {types[f] for f in groups["holbrook_values5"]} == {"score"}
    assert {types[f] for f in groups["demographics6"]} == {"choice"}


def test_canonical_form_fills_defaults_and_resolves_groups():
    profile = parse_profile("mixed", mixed())
    assert profile["features"] == sorted(feature_groups()["mixed18"])
    assert profile["aggregation"] == {
        "choice": {"window": "mean", "user": "distribution_mean", "unknown_gate": True},
        "score": {"window": "mean", "user": "distribution_mean"},
    }
    assert profile["graph"] == {
        "k": 20,
        "min_similarity": None,
        "weighting": "similarity",
    }
    assert profile["unit_dedup"] is False and profile["shuffle"] is False
    explicit = mixed(graph={"k": 20}, unit_dedup=False)
    assert stable_hash(parse_profile("other", explicit)) == stable_hash(profile)


def test_noul_parameters_enter_only_when_used():
    raw = {
        "source": "features",
        "features": ["group:noul30"],
        "table": "noul30-v1",
        "aggregation": {"noul": {"window": "max", "user": "count_softmax"}},
        "similarity": "cosine",
    }
    assert parse_profile("n", raw)["aggregation"]["noul"] == {
        "window": "max",
        "user": "count_softmax",
        "tau": 0.5,
        "temperature": 1.0,
    }
    raw["aggregation"]["noul"] = {"window": "mean", "user": "mean"}
    assert parse_profile("n", raw)["aggregation"]["noul"] == raw["aggregation"]["noul"]
    raw["aggregation"]["noul"]["tau"] = 0.7
    with pytest.raises(ValueError, match="unused"):
        parse_profile("n", raw)


def test_minilm_defaults():
    assert parse_profile("text", {"source": "minilm"}) == {
        "source": "minilm",
        "similarity": "cosine",
        "unit_dedup": False,
        "graph": {"k": 20, "min_similarity": None, "weighting": "similarity"},
        "shuffle": False,
    }


@pytest.mark.parametrize(
    "raw",
    [
        mixed(extra=1),
        mixed(features=["nope"]),
        mixed(features=["group:nope"]),
        mixed(features=["values_play", "group:holbrook_values5"]),
        mixed(aggregation={"score": {}}),
        mixed(aggregation={"score": {}, "choice": {}}),
        mixed(aggregation={"score": {}, "choice": {"unknown_gate": 1}}),
        mixed(aggregation={"score": {"user": "max"}, "choice": {"unknown_gate": True}}),
        mixed(similarity="euclid"),
        mixed(graph={"k": 0}),
        mixed(graph={"k": None, "min_similarity": None}),
        mixed(graph={"weighting": "rank"}),
        mixed(graph={"min_similarity": 1.5}),
        mixed(shuffle=True),  # shuffle controls are derived names
        mixed(unit_dedup="yes"),
        mixed(table="../escape"),
        {"source": "minilm", "similarity": "per_type"},
        {"source": "minilm", "features": ["values_play"]},
        {
            "source": "features",
            "features": ["simplicity"],
            "table": "t",
            "aggregation": {"noul": {"window": "max", "user": "mean"}},
            "similarity": "per_type",
        },
    ],
)
def test_invalid_profiles_are_rejected(raw):
    with pytest.raises(SpecError):
        parse_profile("bad", raw)


def test_invalid_name_and_shape():
    with pytest.raises(SpecError):
        parse_profile("Bad Name", {"source": "minilm"})
    with pytest.raises(SpecError):
        parse_profile("bad", ["source"])


@pytest.mark.parametrize("source", ["qwen3_06b", "bge_base"])
def test_additional_text_encoder_sources(source):
    p = parse_profile(source, {"source": source, "graph": {"k": 5}})
    assert p == {
        "source": source,
        "similarity": "cosine",
        "unit_dedup": False,
        "graph": {"k": 5, "min_similarity": None, "weighting": "similarity"},
        "shuffle": False,
    }


def test_graph_transform_and_csls_spec_validation():
    default = parse_profile("a", {"source": "qwen3_06b"})
    explicit_none = parse_profile(
        "b", {"source": "qwen3_06b", "graph": {"transform": "none", "csls": False}}
    )
    assert stable_hash(default) == stable_hash(explicit_none)
    assert "transform" not in default["graph"] and "csls" not in default["graph"]

    dehub = parse_profile(
        "c", {"source": "qwen3_06b", "graph": {"transform": "abtt3", "csls": True}}
    )
    assert dehub["graph"]["transform"] == "abtt3"
    assert dehub["graph"]["csls"] is True
    assert stable_hash(dehub) != stable_hash(default)

    idf = parse_profile(
        "d",
        {
            "source": "qwen3_06b",
            "graph": {
                "transform": "abtt3",
                "csls": True,
                "weighting": "idf_similarity",
            },
        },
    )
    assert idf["graph"]["weighting"] == "idf_similarity"
    assert stable_hash(idf) != stable_hash(dehub)

    with pytest.raises(SpecError, match="transform"):
        parse_profile("bad", mixed(graph={"transform": "abtt3"}))
    with pytest.raises(SpecError, match="csls"):
        parse_profile("bad", {"source": "qwen3_06b", "graph": {"csls": 1}})
    with pytest.raises(SpecError, match="transform"):
        parse_profile("bad", {"source": "qwen3_06b", "graph": {"transform": "pca"}})
