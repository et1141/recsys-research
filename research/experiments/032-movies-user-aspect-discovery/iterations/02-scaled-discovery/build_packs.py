"""Build Clef-Flash pilot packs (5 work+preference pairs each) from artifacts/questions.json.

Run from the repository root with Python 3.12 and PYTHONPATH=<site-packages>:src:
  python research/experiments/032-movies-user-aspect-discovery/iterations/02-scaled-discovery/build_packs.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from itertools import batched
from pathlib import Path

from recsysup.extraction.schema import digest, load_features

HERE = Path(__file__).resolve().parent
ITER1 = HERE.parent / "01-method-c-plus"
REGISTRY = HERE.parent.parent / "candidates.csv"
STATE = ITER1 / "features-movies-pilot-pack-a" / "movies.state.txt"
# Strict gate wording of preference_violence_gore (iteration 01 pack B), chosen by the researcher.
WORK_START = "WORK."
PREF_START = "First find a phrase"
PREF_REQUIRED = ("Without that phrase choose unknown.", "PREFERENCE.")
# 033 defer axes asked again: new slug -> registry canonical_id.
REPEATED = {
    "adaptation_fidelity_v2": "adaptation_fidelity",
    "humor_subtlety_v2": "humor_subtlety_vs_crudeness",
}
PAIRS_PER_PACK = 5
MAX_SLUG = 40
CTX = 4096
MIN_REVIEW_ROOM = 1000
# Calibrated on the measured 033 input_tokens: iteration 01 packs (about 11,620 bytes of
# questions and state) have a fixed part of about 2,700 tokens.
BYTES_PER_TOKEN = 4.3
SNAKE = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")


def existing_slugs():
    slugs = {"genre", "intensity"}
    with REGISTRY.open(encoding="utf-8") as stream:
        slugs |= {row["jev_slug"] for row in csv.DictReader(stream) if row["jev_slug"]}
    for path in ITER1.glob("features-movies-pilot-*/movies.json"):
        for feature in json.loads(path.read_text(encoding="utf-8"))["features"]:
            slugs.add(re.sub(r"^(work|preference)_", "", feature["id"]))
    return slugs


def check_instructions(slug, side, instructions):
    """Instructions are used verbatim; only their required form is checked."""
    if side == "work" and not instructions.startswith(WORK_START):
        raise ValueError(f'{slug}: work instructions must start with "{WORK_START}"')
    if side == "preference" and not (
        instructions.startswith(PREF_START)
        and all(part in instructions for part in PREF_REQUIRED)
    ):
        raise ValueError(
            f'{slug}: preference instructions must start with "{PREF_START}" and contain {PREF_REQUIRED}'
        )
    return instructions


def make_pair(axis):
    """Validate one axis of questions.json. Returns (features, option values per feature id)."""
    slug = axis["slug"]
    if not SNAKE.fullmatch(slug) or len(slug) > MAX_SLUG:
        raise ValueError(
            f"{slug!r}: slug must be snake_case with at most {MAX_SLUG} characters"
        )
    if not SNAKE.fullmatch(axis["canonical_id"]):
        raise ValueError(f"{slug}: canonical_id must be snake_case")
    if axis["canonical_id"] != REPEATED.get(slug, axis["canonical_id"]):
        raise ValueError(f"{slug}: canonical_id must be {REPEATED[slug]}")
    work, pref, order = axis["work"], axis["preference"], axis["work_low_to_high"]
    for side in (work, pref):
        if not all(SNAKE.fullmatch(option) for option in side["criteria"]):
            raise ValueError(f"{slug}: option ids must be snake_case")
    if (
        len(order) != 5
        or len(set(order)) != 5
        or "unknown" in order
        or set(work["criteria"]) != {*order, "unknown"}
    ):
        raise ValueError(
            f"{slug}: work needs the 5 options of work_low_to_high plus unknown"
        )
    options = list(pref["criteria"])
    if len(options) != 4 or options[0] != "unknown" or options[2] != "either":
        raise ValueError(
            f"{slug}: preference options must be unknown, low pole, either, high pole"
        )
    criteria = {
        "work": {o: work["criteria"][o] for o in [*order, "unknown"]},
        "preference": pref["criteria"],
    }
    features = [
        {
            "id": f"{side}_{slug}",
            "version": 1,
            "description": axis[side]["description"],
            "question": {
                "type": "choice",
                "instructions": check_instructions(
                    slug, side, axis[side]["instructions"]
                ),
                "criteria": criteria[side],
            },
        }
        for side in ("work", "preference")
    ]
    values = {
        f"work_{slug}": dict(zip(order, (0, 0.25, 0.5, 0.75, 1), strict=True)),
        f"preference_{slug}": dict(zip(options[1:], (0, 0.5, 1), strict=True)),
    }
    return features, values


def write_pack(path, features, state):
    path.mkdir(parents=True, exist_ok=False)
    text = json.dumps({"features": features}, indent=1, ensure_ascii=False) + "\n"
    (path / "movies.json").write_text(text, encoding="utf-8")
    (path / "movies.state.txt").write_bytes(state)
    loaded = load_features(path / "movies.json")
    prompt = round((len(text.encode("utf-8")) + len(state)) / BYTES_PER_TOKEN)
    return {
        "pack": path.name,
        "n_questions": len(features),
        "features": [f["id"] for f in features],
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "digest": digest(loaded),
        "est_tokens_without_review": prompt,
        "est_review_room": CTX - prompt,
    }


def assign_packs(axes):
    """{pack number: axis indices}: from the optional "pack" field, else the given order."""
    given = [axis.get("pack") for axis in axes]
    if all(number is None for number in given):
        return {
            i: list(part)
            for i, part in enumerate(batched(range(len(axes)), PAIRS_PER_PACK), 1)
        }
    if not all(type(number) is int and number >= 1 for number in given):
        raise ValueError('Either every axis or none has a positive integer "pack"')
    packs = {}
    for index, number in enumerate(given):
        packs.setdefault(number, []).append(index)
    if max(map(len, packs.values())) > PAIRS_PER_PACK:
        raise ValueError(f"A pack holds at most {PAIRS_PER_PACK} axes")
    return dict(sorted(packs.items()))


def build(questions, out, manifest_path, taken=None):
    axes = json.loads(questions.read_text(encoding="utf-8"))["axes"]
    taken = existing_slugs() if taken is None else set(taken)
    for key in ("slug", "canonical_id"):
        if len({a[key] for a in axes}) != len(axes):
            raise ValueError(f"Duplicate {key} in {questions}")
    collisions = sorted(a["slug"] for a in axes if a["slug"] in taken)
    if not axes or collisions:
        raise ValueError(
            f"No axes, or slugs collide with existing features: {collisions}"
        )
    pairs = [make_pair(axis) for axis in axes]
    features = {}
    for axis, (pair, mapping) in zip(axes, pairs, strict=True):
        for feature in pair:
            features[feature["id"]] = {
                "canonical_id": axis["canonical_id"],
                "slug": axis["slug"],
                "option_values": mapping[feature["id"]],
            }
    state = STATE.read_bytes()
    packs = [
        write_pack(
            out / f"features-pack-{number:02d}",
            [f for i in members for f in pairs[i][0]],
            state,
        )
        for number, members in assign_packs(axes).items()
    ]
    write_pack(out / "features-all", [f for pair, _ in pairs for f in pair], state)
    manifest = {
        "questions_sha256": hashlib.sha256(questions.read_bytes()).hexdigest(),
        "state_sha256": hashlib.sha256(state).hexdigest(),
        "context": CTX,
        "token_estimate": f"(questions + state bytes) / {BYTES_PER_TOKEN}, calibrated on 033 input_tokens",
        "value_convention": "option_values in [0, 1]; analysis uses 2 * value - 1, as in EXP-025 and 033",
        "packs": packs,
        "features": features,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions", type=Path, default=HERE / "artifacts" / "questions.json"
    )
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument(
        "--manifest", type=Path, default=HERE / "artifacts" / "packs_manifest.json"
    )
    args = parser.parse_args()
    for pack in build(args.questions, args.out, args.manifest)["packs"]:
        print(
            f"{pack['pack']}: {pack['n_questions']} questions, ~{pack['est_tokens_without_review']} tokens without review"
        )
        if pack["est_review_room"] < MIN_REVIEW_ROOM:
            print(
                f"WARNING {pack['pack']}: ~{pack['est_review_room']} tokens left for the review "
                f"at context {CTX} (want {MIN_REVIEW_ROOM})",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
