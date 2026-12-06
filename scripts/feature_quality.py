"""Check stored feature answers: validity, window coverage, distributions, agreement.

Reads a central store read-only and prints one JSON report. Each stored answer is
validated again with the extraction client's own rules. A text counts as fully
covered by a recipe when its windows tile the text and any gap is whitespace.
Agreement compares per-review mean values of related features on shared reviews
(Spearman rank correlation).

Usage:
    PYTHONPATH=src python3.12 scripts/feature_quality.py features.sqlite > report.json
"""

import argparse
import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from recsysup.extraction.schema import validate_response

# Related features to compare on the same reviews: (id, version) pairs.
AGREEMENT = [
    [("aesthetics", 1), ("values_aesthetics", 1), ("values_aesthetics", 2)],
    [("durability", 1), ("values_durability", 1)],
    [("sensory_experience", 1), ("values_sensory_experience", 1)],
    [("simplicity", 1), ("simplicity", 2)],
    [("value_for_money", 1), ("value_for_money", 2)],
    [("low_purchase_price", 1), ("low_purchase_price", 2)],
    [("emotional_effect", 1), ("emotional_effect", 2)],
    [("novelty_discovery", 1), ("novelty_discovery", 2)],
]


def scalar(answer):
    """One number per answer: NOUL probability, expected score, or none for choice."""
    if answer["type"] == "noul":
        return answer["noul"]
    if answer["type"] == "score":
        return answer["score"]
    return None


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            result[order[k]] = (i + j) / 2
        i = j + 1
    return result


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / math.sqrt(vx * vy) if vx and vy else None


def answer_stats(db):
    definitions = {
        (fid, version): json.loads(definition)
        for fid, version, definition in db.execute(
            "SELECT id, version, definition FROM features"
        )
    }
    stats = {}
    query = (
        "SELECT w.recipe_id, a.feature_id, a.feature_version, a.value "
        "FROM answers a JOIN windows w ON w.id = a.window_id"
    )
    for recipe_id, fid, version, value in db.execute(query):
        key = (recipe_id, fid, version)
        item = stats.get(key)
        if item is None:
            item = stats[key] = {
                "n": 0,
                "invalid": 0,
                "first_error": None,
                "sum": 0.0,
                "sum_sq": 0.0,
                "positive": 0,
                "choices": Counter(),
            }
        item["n"] += 1
        answer = json.loads(value)
        definition = definitions[(fid, version)]
        try:
            validate_response(
                {"answers": {fid: answer}, "model": "stored"}, [definition]
            )
        except (TypeError, ValueError) as error:
            item["invalid"] += 1
            item["first_error"] = item["first_error"] or str(error)
            continue
        number = scalar(answer)
        if number is not None:
            item["sum"] += number
            item["sum_sq"] += number * number
            item["positive"] += number >= 0.5 if answer["type"] == "noul" else 0
        else:
            item["choices"][answer["choice"]] += 1
    report = []
    for (recipe_id, fid, version), item in sorted(stats.items()):
        kind = definitions[(fid, version)]["question"]["type"]
        valid = item["n"] - item["invalid"]
        row = {
            "recipe": recipe_id[:12],
            "feature": f"{fid}:{version}",
            "type": kind,
            "answers": item["n"],
            "invalid": item["invalid"],
            "first_error": item["first_error"],
        }
        if valid and kind in ("noul", "score"):
            mean = item["sum"] / valid
            row["mean"] = round(mean, 4)
            row["std"] = round(
                math.sqrt(max(item["sum_sq"] / valid - mean * mean, 0)), 4
            )
            if kind == "noul":
                row["share_ge_0.5"] = round(item["positive"] / valid, 4)
        if valid and kind == "choice":
            row["top_choices"] = [
                [choice, round(count / valid, 4)]
                for choice, count in item["choices"].most_common(3)
            ]
        top_share = (
            row["top_choices"][0][1]
            if kind == "choice" and valid
            else max(row.get("share_ge_0.5", 0.5), 1 - row.get("share_ge_0.5", 0.5))
        )
        row["near_constant"] = bool(valid) and (
            top_share > 0.98 or row.get("std", 1) < 0.02
        )
        report.append(row)
    return report


def window_coverage(db):
    """Per recipe: texts whose windows tile the text, gaps whitespace only."""
    result = defaultdict(Counter)
    query = (
        "SELECT w.recipe_id, w.text_hash, w.start, w.end, length(t.text) "
        "FROM windows w JOIN texts t ON t.hash = w.text_hash "
        "ORDER BY w.recipe_id, w.text_hash, w.start"
    )
    current = None
    state = None

    def close():
        if current is None:
            return
        recipe_id, text_hash = current
        position, length, gaps, overlap = state
        tail = position < length and text(text_hash)[position:].strip()
        complete = not overlap and not tail and not gaps
        result[recipe_id[:12]]["complete" if complete else "incomplete"] += 1

    def text(text_hash):
        return db.execute(
            "SELECT text FROM texts WHERE hash=?", (text_hash,)
        ).fetchone()[0]

    for recipe_id, text_hash, start, end, length in db.execute(query):
        if (recipe_id, text_hash) != current:
            close()
            current = (recipe_id, text_hash)
            state = [0, length, 0, False]
        position = state[0]
        if start < position:
            state[3] = True
        elif start > position and text(text_hash)[position:start].strip():
            state[2] += 1
        state[0] = max(position, end)
    close()
    return {recipe: dict(counts) for recipe, counts in sorted(result.items())}


def agreement(db):
    report = []
    for group in AGREEMENT:
        per_feature = {}
        for fid, version in group:
            values = defaultdict(list)
            query = (
                "SELECT r.dataset, r.review_id, a.value FROM answers a "
                "JOIN windows w ON w.id = a.window_id "
                "JOIN reviews r ON r.text_hash = w.text_hash "
                "WHERE a.feature_id = ? AND a.feature_version = ?"
            )
            for dataset, review_id, value in db.execute(query, (fid, version)):
                number = scalar(json.loads(value))
                if number is not None:
                    values[(dataset, review_id)].append(number)
            if values:
                per_feature[(fid, version)] = {
                    k: sum(v) / len(v) for k, v in values.items()
                }
        names = list(per_feature)
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                shared = sorted(per_feature[first].keys() & per_feature[second].keys())
                if not shared:
                    continue
                datasets = Counter(dataset for dataset, _ in shared)
                rho = spearman(
                    [per_feature[first][k] for k in shared],
                    [per_feature[second][k] for k in shared],
                )
                report.append(
                    {
                        "pair": [f"{first[0]}:{first[1]}", f"{second[0]}:{second[1]}"],
                        "reviews": len(shared),
                        "datasets": dict(datasets),
                        "spearman": None if rho is None else round(rho, 3),
                    }
                )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("--skip-agreement", action="store_true")
    args = parser.parse_args(argv)
    db = sqlite3.connect(f"file:{args.store.resolve()}?mode=ro&immutable=1", uri=True)
    report = {
        "coverage": [
            dict(zip([c[0] for c in cursor.description], row, strict=True))
            for cursor in [db.execute("SELECT * FROM coverage")]
            for row in cursor.fetchall()
        ],
        "answers": answer_stats(db),
        "windows": window_coverage(db),
    }
    if not args.skip_agreement:
        report["agreement"] = agreement(db)
    json.dump(report, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
