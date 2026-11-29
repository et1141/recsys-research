"""Versioned feature definitions and native JEV answer validation."""

import hashlib
import json
import math
from pathlib import Path


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def load_features(path: Path, selected=None):
    data = json.loads(path.read_text(encoding="utf-8"))
    features = data["features"]
    if not isinstance(features, list) or not features:
        raise ValueError("features must be a nonempty list")
    seen = set()
    for feature in features:
        if set(feature) != {"id", "version", "description", "question"}:
            raise ValueError("Feature requires id, version, description and question")
        if (
            not isinstance(feature["id"], str)
            or not feature["id"].strip()
            or feature["id"] in seen
        ):
            raise ValueError("Feature IDs must be unique nonempty strings")
        seen.add(feature["id"])
        if type(feature["version"]) is not int or feature["version"] < 1:
            raise ValueError("Feature version must be a positive integer")
        if not isinstance(feature["description"], str):
            raise TypeError("Feature description must be a string")
        question = feature["question"]
        if not isinstance(question, dict) or set(question) != {
            "type",
            "instructions",
            "criteria",
        }:
            raise ValueError("Question requires type, instructions and criteria")
        if question["type"] not in {"noul", "choice", "score"}:
            raise ValueError("Supported question types: noul, choice, score")
        if (
            not isinstance(question["instructions"], str)
            or not question["instructions"].strip()
        ):
            raise ValueError("Question instructions must be nonempty")
        criteria = question["criteria"]
        if question["type"] == "score":
            if (
                not isinstance(criteria, list)
                or not 2 <= len(criteria) <= 10
                or not all(
                    isinstance(level, str) and level.strip() for level in criteria
                )
                or len(set(criteria)) != len(criteria)
            ):
                raise ValueError(
                    "Score criteria require 2 to 10 distinct ordered level descriptions"
                )
            continue
        if (
            not isinstance(criteria, dict)
            or not 2 <= len(criteria) <= 255
            or not all(
                isinstance(k, str) and k and isinstance(v, str) and v.strip()
                for k, v in criteria.items()
            )
        ):
            raise ValueError(
                "Criteria require 2 to 255 named options with descriptions"
            )
        if question["type"] == "noul" and set(criteria) != {"true", "false"}:
            raise ValueError("NOUL criteria must be true and false")
    if selected is not None:
        wanted = set(selected)
        if not wanted or wanted - seen:
            raise ValueError(f"Unknown or empty feature selection: {wanted - seen}")
        features = [f for f in features if f["id"] in wanted]
    return sorted(features, key=lambda feature: feature["id"])


def probability(value):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError("Expected finite probability in [0,1]")
    return value


def validate_response(raw, features):
    if not isinstance(raw, dict):
        raise TypeError("Expected a response object")
    answers = raw.get("answers")
    if not isinstance(answers, dict) or set(answers) != {f["id"] for f in features}:
        raise ValueError("Response answer IDs differ from requested features")
    if not isinstance(raw.get("model"), str) or not raw["model"]:
        raise ValueError("Missing response model identity")
    for feature in features:
        answer = answers[feature["id"]]
        question = feature["question"]
        if not isinstance(answer, dict) or answer.get("type") != question["type"]:
            raise ValueError("Response answer type differs from question")
        if question["type"] == "noul":
            probability(answer.get("noul"))
        elif question["type"] == "choice":
            probs = answer.get("probabilities")
            if not isinstance(probs, dict) or set(probs) != set(question["criteria"]):
                raise ValueError("Response category probabilities differ from criteria")
            values = [probability(v) for v in probs.values()]
            choice = answer.get("choice")
            if (
                abs(sum(values) - 1) > 1e-4
                or not isinstance(choice, str)
                or choice not in probs
            ):
                raise ValueError("Invalid category distribution or choice")
            if probs[choice] + 1e-6 < max(values):
                raise ValueError("Category choice is not an argmax")
            if "confidence" in answer:
                probability(answer["confidence"])
        elif question["type"] == "score":
            legend = {str(i): level for i, level in enumerate(question["criteria"])}
            probs = answer.get("probabilities")
            if not isinstance(probs, dict) or set(probs) != set(legend):
                raise ValueError("Score probability indices differ from scale")
            values = [probability(probs[str(i)]) for i in range(len(legend))]
            # Accommodate native implementations that round each probability to 4 decimals.
            rounding_tolerance = 5e-5 * len(values) + 1e-6
            if abs(sum(values) - 1) > rounding_tolerance:
                raise ValueError("Invalid score probability distribution")
            if answer.get("legend") != legend:
                raise ValueError("Score legend differs from requested ordered scale")
            score = answer.get("score")
            if (
                not isinstance(score, (int, float))
                or isinstance(score, bool)
                or not math.isfinite(score)
                or not 0 <= score <= len(values) - 1
            ):
                raise ValueError("Score must be finite and within the requested scale")
            expected = sum(i * value for i, value in enumerate(values))
            tolerance = 5e-5 * sum(range(len(values))) + 5e-5 + 1e-6
            if abs(score - expected) > tolerance:
                raise ValueError("Score differs from probability-weighted level index")
            if "confidence" in answer:
                probability(answer["confidence"])
        else:
            raise ValueError("Unsupported response type")
    canonical(raw)
