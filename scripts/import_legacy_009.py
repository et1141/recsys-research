"""Convert a legacy experiment-009 30-NOUL database into an extraction store (v1).

The legacy client stored per-window native answers, offsets and completion time
inside `results.chunks`, but not the request body. Each imported window keeps the
native answers, usage and model fields as its response. Its request records that
the body was not retained and points to the legacy recipe, which holds the exact
question set. Review texts come from the original input file and must match the
stored SHA-256. The legacy labels are thresholded copies of the native values and
are not imported.

Usage:
    PYTHONPATH=src python3.12 scripts/import_legacy_009.py \
        --legacy extraction.sqlite --input reviews.jsonl \
        --dataset amazon-instruments-raw-v1 --output legacy-instruments.sqlite
"""

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

from recsysup.extraction.schema import canonical
from recsysup.extraction.store import Store

MODEL_ID = "clef-flash-q4km-b12676-ctx6144-rtx3080-legacy009-v1"


def legacy_features(recipe):
    descriptions = {f["id"]: f["description"] for f in recipe["features"]}
    return [
        {
            "id": fid,
            "version": 1,
            "description": descriptions[fid],
            "question": question,
        }
        for fid, question in recipe["questions"].items()
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Original JSONL")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output exists; write a new file")
    legacy = sqlite3.connect(f"file:{args.legacy}?mode=ro&immutable=1", uri=True)
    recipe = json.loads(
        legacy.execute("SELECT value FROM metadata WHERE key='recipe'").fetchone()[0]
    )
    if any(q["type"] != "noul" for q in recipe["questions"].values()):
        raise ValueError("Expected a NOUL-only legacy recipe")
    features = legacy_features(recipe)
    total = legacy.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    stats = {"rows": 0, "windows": 0, "missing_rows": 0}
    with Store(args.output) as store, args.input.open(encoding="utf-8") as source:
        recipe_id = store.register(
            MODEL_ID,
            recipe["runtime_identity"],
            features,
            {
                "legacy_recipe": recipe,
                "legacy_source": "experiment 009 exp_temp extract",
            },
        )
        db = store.db
        for line in source:
            row = json.loads(line)
            found = legacy.execute(
                "SELECT text_sha256, chunks FROM results WHERE row_id=?",
                (row["row_id"],),
            ).fetchone()
            if found is None:
                stats["missing_rows"] += 1
                continue
            text_hash, chunks = found
            if hashlib.sha256(row["text"].encode("utf-8")).hexdigest() != text_hash:
                raise ValueError(f"Text hash mismatch for row {row['row_id']}")
            review_id = str(row.get("review_id", row["row_id"]))
            store.add_review(args.dataset, review_id, row["text"])
            stats["rows"] += 1
            with db:
                for chunk in json.loads(chunks):
                    answers = chunk["native_answers"]
                    if set(answers) != {f["id"] for f in features}:
                        raise ValueError(f"Answer keys differ for row {row['row_id']}")
                    cursor = db.execute(
                        "INSERT OR IGNORE INTO windows"
                        "(text_hash,recipe_id,start,end,request,response,worker,completed_at) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (
                            text_hash,
                            recipe_id,
                            int(chunk["start"]),
                            int(chunk["end"]),
                            canonical({"not_retained": "see recipe legacy_recipe"}),
                            canonical(
                                {
                                    "answers": answers,
                                    "usage": chunk.get("usage"),
                                    "model": chunk.get("model"),
                                }
                            ),
                            None,
                            chunk["completed_utc"],
                        ),
                    )
                    if not cursor.rowcount:
                        continue
                    stats["windows"] += 1
                    db.executemany(
                        "INSERT INTO answers VALUES (?,?,?,?)",
                        [
                            (cursor.lastrowid, f["id"], 1, canonical(answers[f["id"]]))
                            for f in features
                        ],
                    )
    stats["legacy_results"] = total
    stats["recipe_id"] = recipe_id
    print(json.dumps(stats))
    if stats["rows"] != total:
        print("Not every legacy result matched an input row", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
