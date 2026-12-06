"""Import run databases into one central extraction store.

A run writes its own local database (one SQLite writer). This command copies
its definitions, reviews, windows and answers into the central store. Rows are
immutable: a changed definition or review text under an existing key is an error.
A window that the central store already holds is kept and not copied again.
"""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

from .store import Store

COVERAGE = """
DROP TABLE IF EXISTS coverage;
CREATE TABLE coverage AS
WITH reviewed AS (
  SELECT r.dataset, w.recipe_id, COUNT(*) AS reviews
  FROM reviews r
  JOIN (SELECT DISTINCT text_hash, recipe_id FROM windows) w ON w.text_hash = r.text_hash
  GROUP BY r.dataset, w.recipe_id
),
totals AS (SELECT dataset, COUNT(*) AS reviews FROM reviews GROUP BY dataset)
SELECT reviewed.dataset,
       json_extract(f.value, '$.id') AS feature_id,
       json_extract(f.value, '$.version') AS feature_version,
       json_extract(f.value, '$.question.type') AS question_type,
       recipes.model_id,
       reviewed.recipe_id,
       json_array_length(recipes.definition, '$.features') AS questions_per_request,
       reviewed.reviews AS reviews_with_answers,
       totals.reviews AS dataset_reviews
FROM reviewed
JOIN totals USING (dataset)
JOIN recipes ON recipes.id = reviewed.recipe_id
JOIN json_each(recipes.definition, '$.features') f
ORDER BY 1, 2, 3, 5;
CREATE VIEW IF NOT EXISTS feature_catalog AS
SELECT id AS feature_id, version,
       json_extract(definition, '$.question.type') AS question_type,
       json_extract(definition, '$.description') AS description,
       json_extract(definition, '$.question.instructions') AS question,
       json_extract(definition, '$.question.criteria') AS criteria
FROM features;
"""


def conflicts(db, query):
    # fetchall closes the statement, so the source can be detached afterwards.
    rows = db.execute(query + " LIMIT 5").fetchall()
    return [tuple(row) for row in rows]


DATASET = "COALESCE((SELECT new FROM temp.renames WHERE old = s.dataset), s.dataset)"


def merge_one(db, source):
    # Sources are finished snapshots or backups: open them read-only and immutable.
    uri = f"file:{quote(str(Path(source).resolve()))}?mode=ro&immutable=1"
    db.execute("ATTACH DATABASE ? AS src", (uri,))
    try:
        version = db.execute("PRAGMA src.user_version").fetchone()[0]
        if version != 1:
            raise ValueError(f"{source}: unsupported store version {version}")
        checks = {
            "model": "SELECT s.id FROM src.models s JOIN models m USING (id) WHERE s.metadata != m.metadata",
            "feature": "SELECT s.id, s.version FROM src.features s JOIN features f USING (id, version) WHERE s.definition != f.definition",
            "review": f"SELECT s.dataset, s.review_id FROM src.reviews s JOIN reviews r ON r.dataset = {DATASET} AND r.review_id = s.review_id WHERE s.text_hash != r.text_hash",
        }
        for name, query in checks.items():
            found = conflicts(db, query)
            if found:
                raise ValueError(
                    f"{source}: changed {name} under existing key: {found}"
                )
        before = db.execute("SELECT COUNT(*) FROM windows").fetchone()[0]
        with db:
            for table in ("models", "features", "recipes", "texts", "splits"):
                db.execute(f"INSERT OR IGNORE INTO {table} SELECT * FROM src.{table}")
            db.execute(
                "INSERT OR IGNORE INTO reviews "
                f"SELECT {DATASET}, s.review_id, s.text_hash FROM src.reviews s"
            )
            db.execute(
                "INSERT OR IGNORE INTO windows(text_hash,recipe_id,start,end,request,response,worker,completed_at) "
                "SELECT text_hash,recipe_id,start,end,request,response,worker,completed_at FROM src.windows"
            )
            db.execute(
                "INSERT OR IGNORE INTO answers "
                "SELECT w.id, a.feature_id, a.feature_version, a.value FROM src.answers a "
                "JOIN src.windows s ON s.id = a.window_id "
                "JOIN windows w ON (w.text_hash, w.recipe_id, w.start, w.end) = (s.text_hash, s.recipe_id, s.start, s.end)"
            )
        added = db.execute("SELECT COUNT(*) FROM windows").fetchone()[0] - before
        offered = db.execute("SELECT COUNT(*) FROM src.windows").fetchone()[0]
        return {
            "source": str(source),
            "windows_added": added,
            "windows_already_present": offered - added,
        }
    finally:
        db.execute("DETACH DATABASE src")


def merge(target, sources, renames=None):
    """Merge sources; `renames` maps a source dataset name to its central name."""
    with Store(target):
        pass  # Create or validate the schema.
    # URI filenames let ATTACH open each source read-only.
    target = quote(str(Path(target).resolve()))
    with closing(sqlite3.connect(f"file:{target}", uri=True, timeout=30)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("CREATE TEMP TABLE renames(old TEXT PRIMARY KEY, new TEXT NOT NULL)")
        db.executemany("INSERT INTO temp.renames VALUES (?,?)", (renames or {}).items())
        db.commit()  # An open transaction would block DETACH.
        results = [merge_one(db, source) for source in sources]
        db.executescript(COVERAGE)
        db.commit()
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--into", type=Path, required=True, help="Central store")
    parser.add_argument(
        "--rename",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="Store reviews of source dataset OLD under the central name NEW",
    )
    parser.add_argument("sources", nargs="+", type=Path, help="Run databases")
    args = parser.parse_args(argv)
    if any("=" not in item for item in args.rename):
        parser.error("Use --rename OLD=NEW")
    renames = dict(item.split("=", 1) for item in args.rename)
    for result in merge(args.into, args.sources, renames):
        print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
