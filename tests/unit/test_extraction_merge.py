"""Central store import: provenance-preserving, idempotent, conflict-checked."""

import json
import sqlite3
from contextlib import closing

import pytest

from recsysup.extraction.merge import merge
from recsysup.extraction.store import Store


def feature(fid, version=1, text="Question"):
    return {
        "id": fid,
        "version": version,
        "description": "Test feature",
        "question": {
            "type": "noul",
            "instructions": text,
            "criteria": {"true": "Yes", "false": "No"},
        },
    }


def make_run(path, dataset, reviews, features, model="model-v1"):
    with Store(path) as store:
        recipe = store.register(model, {}, features, {"questions": "test"})
        for review_id, text in reviews:
            text_hash = store.add_review(dataset, review_id, text)
            raw = {
                "answers": {f["id"]: {"type": "noul", "noul": 0.5} for f in features}
            }
            store.save(text_hash, recipe, 0, len(text), {"state": text}, raw, "lab01")
    return recipe


def count(path, table):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_merge_combines_runs_and_is_idempotent(tmp_path):
    a = tmp_path / "a.sqlite"
    b = tmp_path / "b.sqlite"
    central = tmp_path / "central.sqlite"
    make_run(a, "books-v1", [("1", "good"), ("2", "bad")], [feature("x")])
    make_run(b, "books-v1", [("2", "bad"), ("3", "fine")], [feature("x")])
    first = merge(central, [a, b])
    assert [r["windows_added"] for r in first] == [2, 1]
    assert first[1]["windows_already_present"] == 1
    assert count(central, "reviews") == 3
    assert count(central, "answers") == 3
    again = merge(central, [a, b])
    assert sum(r["windows_added"] for r in again) == 0
    assert count(central, "answers") == 3


def test_coverage_lists_each_feature_per_dataset_and_model(tmp_path):
    a = tmp_path / "a.sqlite"
    central = tmp_path / "central.sqlite"
    make_run(a, "books-v1", [("1", "good"), ("2", "")], [feature("x"), feature("y")])
    merge(central, [a])
    with closing(sqlite3.connect(central)) as db:
        rows = db.execute(
            "SELECT dataset, feature_id, model_id, questions_per_request, "
            "reviews_with_answers, dataset_reviews FROM coverage"
        ).fetchall()
        catalog = db.execute("SELECT feature_id, question_type FROM feature_catalog")
        assert sorted(catalog.fetchall()) == [("x", "noul"), ("y", "noul")]
    assert rows == [
        ("books-v1", "x", "model-v1", 2, 2, 2),
        ("books-v1", "y", "model-v1", 2, 2, 2),
    ]


def test_rename_puts_two_source_names_under_one_dataset(tmp_path):
    a = tmp_path / "a.sqlite"
    b = tmp_path / "b.sqlite"
    central = tmp_path / "central.sqlite"
    make_run(a, "memorycd-long", [("1", "good")], [feature("x")])
    make_run(b, "memorycd-short", [("1", "good"), ("2", "bad")], [feature("y")])
    merge(central, [a, b], {"memorycd-short": "memorycd-long"})
    with closing(sqlite3.connect(central)) as db:
        datasets = db.execute("SELECT DISTINCT dataset FROM reviews").fetchall()
        rows = db.execute(
            "SELECT feature_id, reviews_with_answers, dataset_reviews FROM coverage"
        ).fetchall()
    assert datasets == [("memorycd-long",)]
    assert sorted(rows) == [("x", 1, 2), ("y", 2, 2)]


def test_changed_feature_definition_is_rejected(tmp_path):
    a = tmp_path / "a.sqlite"
    b = tmp_path / "b.sqlite"
    central = tmp_path / "central.sqlite"
    make_run(a, "books-v1", [("1", "good")], [feature("x")])
    make_run(b, "books-v1", [("2", "bad")], [feature("x", text="Other question")])
    merge(central, [a])
    with pytest.raises(ValueError, match="changed feature"):
        merge(central, [b])
    assert count(central, "reviews") == 1


def test_changed_review_text_is_rejected(tmp_path):
    a = tmp_path / "a.sqlite"
    b = tmp_path / "b.sqlite"
    central = tmp_path / "central.sqlite"
    make_run(a, "books-v1", [("1", "good")], [feature("x")])
    make_run(b, "books-v1", [("1", "edited")], [feature("x")])
    merge(central, [a])
    with pytest.raises(ValueError, match="changed review"):
        merge(central, [b])
    with closing(sqlite3.connect(central)) as db:
        value = db.execute("SELECT value FROM answers").fetchone()[0]
    assert json.loads(value)["noul"] == 0.5
