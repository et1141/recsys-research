"""Persistence and native answer contract checks without live inference."""

import json
import sqlite3

import pytest

from recsysup.extraction.schema import load_features, validate_response
from recsysup.extraction.store import Store


@pytest.fixture
def features(tmp_path):
    values = [
        {
            "id": "a",
            "version": 1,
            "description": "A",
            "question": {
                "type": "noul",
                "instructions": "A?",
                "criteria": {"true": "Yes", "false": "No"},
            },
        },
        {
            "id": "b",
            "version": 1,
            "description": "B",
            "question": {
                "type": "choice",
                "instructions": "B?",
                "criteria": {"x": "X", "y": "Y"},
            },
        },
    ]
    path = tmp_path / "features.json"
    path.write_text(json.dumps({"features": values}), encoding="utf-8")
    return load_features(path)


def response():
    return {
        "model": "native",
        "answers": {
            "a": {"type": "noul", "noul": 0.7},
            "b": {
                "type": "choice",
                "choice": "x",
                "probabilities": {"x": 0.8, "y": 0.2},
            },
        },
    }


def test_native_types_preserved_and_invalid_distribution_rejected(features):
    raw = response()
    validate_response(raw, features)
    raw["answers"]["b"]["probabilities"]["y"] = 0.5
    with pytest.raises(ValueError):
        validate_response(raw, features)
    raw = response()
    raw["answers"]["a"]["noul"] = True
    with pytest.raises(ValueError):
        validate_response(raw, features)


def test_optional_choice_confidence_must_be_a_probability(features):
    raw = response()
    raw["answers"]["b"]["confidence"] = 0.6
    validate_response(raw, features)
    for invalid in (None, True, 1.1):
        raw["answers"]["b"]["confidence"] = invalid
        with pytest.raises(ValueError, match="Expected finite probability"):
            validate_response(raw, features)


def test_resume_deduplication_model_and_prompt_isolation(tmp_path, features):
    path = tmp_path / "store.sqlite"
    with Store(path) as store:
        recipe = store.register("model-v1", {}, features, {"state": "one"})
        text = store.add_review("dataset-v1", 1, "review")
        assert store.add_review("dataset-v1", 2, "review") == text
        store.save(text, recipe, 0, 6, {"state": "review"}, response(), "lab01")
        store.save(text, recipe, 0, 6, {}, response(), "lab02")
        assert store.db.execute("SELECT count(*) FROM answers").fetchone()[0] == 2
        assert store.db.execute("SELECT count(*) FROM reviews").fetchone()[0] == 2
        other = store.register("model-v2", {}, features, {"state": "one"})
        assert not store.completed(text, other, 0, 6)
        changed = store.register("model-v1", {}, features, {"state": "two"})
        assert not store.completed(text, changed, 0, 6)
        store.split(text, recipe, 0, 12, 6)
    with Store(path) as store:
        assert store.completed(text, recipe, 0, 6)
        assert store.split_point(text, recipe, 0, 12) == 6
        with pytest.raises(ValueError, match="text changed"):
            store.add_review("dataset-v1", 1, "changed")


def test_recipe_identity_includes_canonical_metadata_across_stores(tmp_path, features):
    first = {"revision": "one", "runtime": {"ctx": 4096, "batch": 512}}
    reordered = {"runtime": {"batch": 512, "ctx": 4096}, "revision": "one"}
    changed = {**first, "revision": "two"}
    ids = []
    for index, metadata in enumerate((first, reordered, changed)):
        with Store(tmp_path / f"store-{index}.sqlite") as store:
            ids.append(store.register("model", metadata, features, {}))
    assert ids[0] == ids[1]
    assert ids[0] != ids[2]


def test_definitions_cannot_change_silently(tmp_path, features):
    with Store(tmp_path / "store.sqlite") as store:
        store.register("model", {"revision": "one"}, features, {})
        with pytest.raises(ValueError, match="Changed models"):
            store.register("model", {"revision": "two"}, features, {})
        features[0]["question"]["instructions"] = "Changed?"
        with pytest.raises(ValueError, match="Changed features"):
            store.register("model", {"revision": "one"}, features, {})


def test_window_and_answers_are_atomic(tmp_path, features):
    with Store(tmp_path / "store.sqlite") as store:
        recipe = store.register("model", {}, features, {})
        text = store.add_review("data", 1, "review")
        with pytest.raises(KeyError):
            store.save(text, recipe, 0, 6, {}, {"answers": {}}, None)
        assert not store.completed(text, recipe, 0, 6)
        store.save(text, recipe, 0, 6, {}, response(), "lab01")
        backup = tmp_path / "backup.sqlite"
        store.backup(backup)
    with sqlite3.connect(backup) as db:
        assert db.execute("SELECT count(*) FROM answers").fetchone()[0] == 2


def test_existing_legacy_database_is_not_modified(tmp_path):
    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE results(row_id INTEGER PRIMARY KEY)")
    with pytest.raises(ValueError, match="import it separately"):
        Store(path)
