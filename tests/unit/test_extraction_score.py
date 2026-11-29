"""Ordered native score validation and persistence alongside other answer types."""

import copy
import json

import pytest

from recsysup.extraction.schema import load_features, validate_response
from recsysup.extraction.store import Store


def definition():
    return {
        "id": "ordinal",
        "version": 1,
        "description": "Ordered test scale",
        "question": {
            "type": "score",
            "instructions": "Select the degree.",
            "criteria": ["Level zero", "Level one", "Level two"],
        },
    }


def response():
    return {
        "model": "clef",
        "answers": {
            "ordinal": {
                "type": "score",
                "score": 1.5,
                "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6},
                "legend": {"0": "Level zero", "1": "Level one", "2": "Level two"},
                "confidence": 0.6,
            }
        },
    }


@pytest.mark.parametrize(("kind", "maximum"), [("score", 10), ("choice", 255)])
def test_criteria_count_matches_pinned_clef_limits(tmp_path, kind, maximum):
    feature = definition()
    path = tmp_path / "features.json"
    for count in (2, maximum, maximum + 1):
        levels = [f"Level {i}" for i in range(count)]
        criteria = (
            levels
            if kind == "score"
            else {str(i): level for i, level in enumerate(levels)}
        )
        feature["question"].update(type=kind, criteria=criteria)
        path.write_text(json.dumps({"features": [feature]}), encoding="utf-8")
        if count <= maximum:
            assert load_features(path) == [feature]
        else:
            with pytest.raises(ValueError, match=f"2 to {maximum}"):
                load_features(path)


def test_score_definition_preserves_order(tmp_path):
    path = tmp_path / "features.json"
    feature = definition()
    path.write_text(json.dumps({"features": [feature]}))
    assert load_features(path) == [feature]


@pytest.mark.parametrize(
    "criteria",
    [
        {"low": "Low", "high": "High"},
        [],
        ["One"],
        ["Same", "Same"],
        ["One", ""],
        ["One", 2],
    ],
)
def test_invalid_score_scale_rejected(tmp_path, criteria):
    feature = definition()
    feature["question"]["criteria"] = criteria
    path = tmp_path / "features.json"
    path.write_text(json.dumps({"features": [feature]}))
    with pytest.raises(ValueError, match="Score criteria"):
        load_features(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("score", True),
        ("score", float("nan")),
        ("score", -0.1),
        ("score", 2.1),
        ("score", 1.1),
        ("probabilities", {"low": 0.1, "1": 0.3, "2": 0.6}),
        ("probabilities", {"0": 0.1, "1": 0.3, "2": 0.7}),
        ("legend", {"0": "Level two", "1": "Level one", "2": "Level zero"}),
        ("confidence", float("inf")),
    ],
)
def test_invalid_score_response_rejected(field, value):
    raw = response()
    raw["answers"]["ordinal"][field] = value
    with pytest.raises(ValueError):
        validate_response(raw, [definition()])


def test_rounded_native_probabilities_accepted():
    feature = definition()
    feature["question"]["criteria"].append("Level three")
    raw = response()
    answer = raw["answers"]["ordinal"]
    answer.update(
        score=1.3333,
        probabilities={"0": 0.3333, "1": 0.1111, "2": 0.4444, "3": 0.1111},
        legend={
            str(i): value for i, value in enumerate(feature["question"]["criteria"])
        },
    )
    validate_response(raw, [feature])


def test_mixed_types_raw_storage_and_resume(tmp_path):
    features = [definition()]
    raw = response()
    for kind, answer, criteria in [
        ("noul", {"type": "noul", "noul": 0.8}, {"true": "Yes", "false": "No"}),
        (
            "choice",
            {"type": "choice", "choice": "a", "probabilities": {"a": 0.8, "b": 0.2}},
            {"a": "A", "b": "B"},
        ),
    ]:
        feature = copy.deepcopy(definition())
        feature["id"] = kind
        feature["question"].update(type=kind, criteria=criteria)
        features.append(feature)
        raw["answers"][kind] = answer
    validate_response(raw, features)
    path = tmp_path / "store.sqlite"
    with Store(path) as store:
        recipe = store.register("clef-v1", {}, features, {})
        text = store.add_review("test", 1, "text")
        store.save(text, recipe, 0, 4, {}, raw, "lab01")
    with Store(path) as store:
        assert store.completed(text, recipe, 0, 4)
        stored = json.loads(
            store.db.execute(
                "SELECT value FROM answers WHERE feature_id='ordinal'"
            ).fetchone()[0]
        )
        assert stored == raw["answers"]["ordinal"]
        changed = copy.deepcopy(features)
        changed[0]["version"] = 2
        changed[0]["question"]["criteria"].reverse()
        new_recipe = store.register("clef-v1", {}, changed, {})
        assert new_recipe != recipe
        assert not store.completed(text, new_recipe, 0, 4)
