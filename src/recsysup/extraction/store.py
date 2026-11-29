"""SQLite store with immutable definitions and atomic window results."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .schema import canonical, digest

SCHEMA = """
CREATE TABLE IF NOT EXISTS models(id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS features(id TEXT, version INTEGER, definition TEXT NOT NULL,
 PRIMARY KEY(id,version));
CREATE TABLE IF NOT EXISTS recipes(id TEXT PRIMARY KEY, model_id TEXT NOT NULL REFERENCES models(id),
 definition TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS texts(hash TEXT PRIMARY KEY, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reviews(dataset TEXT, review_id TEXT, text_hash TEXT NOT NULL REFERENCES texts(hash),
 PRIMARY KEY(dataset,review_id));
CREATE TABLE IF NOT EXISTS splits(text_hash TEXT REFERENCES texts(hash), recipe_id TEXT REFERENCES recipes(id),
 start INTEGER, end INTEGER, middle INTEGER NOT NULL, PRIMARY KEY(text_hash,recipe_id,start,end));
CREATE TABLE IF NOT EXISTS windows(id INTEGER PRIMARY KEY, text_hash TEXT NOT NULL REFERENCES texts(hash),
 recipe_id TEXT NOT NULL REFERENCES recipes(id), start INTEGER NOT NULL, end INTEGER NOT NULL,
 request TEXT NOT NULL, response TEXT NOT NULL, worker TEXT, completed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
 UNIQUE(text_hash,recipe_id,start,end));
CREATE TABLE IF NOT EXISTS answers(window_id INTEGER REFERENCES windows(id), feature_id TEXT, feature_version INTEGER,
 value TEXT NOT NULL, PRIMARY KEY(window_id,feature_id),
 FOREIGN KEY(feature_id,feature_version) REFERENCES features(id,version));
"""


class Store:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("PRAGMA foreign_keys=ON")
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1):
            self.db.close()
            raise ValueError("Unsupported extraction database schema version")
        if (
            version == 0
            and self.db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchone()
        ):
            self.db.close()
            raise ValueError(
                "Existing database is not an extraction store; import it separately"
            )
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.db.execute("PRAGMA user_version=1")
        self.db.commit()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.db.close()

    def register(self, model_id, model_metadata, features, recipe):
        if not isinstance(model_metadata, dict):
            raise TypeError("Model metadata must be a JSON object")
        definition = {
            **recipe,
            "model_id": model_id,
            "model_metadata": model_metadata,
            "features": features,
        }
        recipe_id = digest(definition)
        with self.db:
            self._immutable("models", (model_id,), canonical(model_metadata))
            for feature in features:
                self._immutable(
                    "features", (feature["id"], feature["version"]), canonical(feature)
                )
            self.db.execute(
                "INSERT OR IGNORE INTO recipes VALUES (?,?,?)",
                (recipe_id, model_id, canonical(definition)),
            )
        return recipe_id

    def _immutable(self, table, keys, value):
        columns = {
            "models": ("id", "metadata"),
            "features": ("id", "version", "definition"),
        }[table]
        where = " AND ".join(f"{column}=?" for column in columns[:-1])
        existing = self.db.execute(
            f"SELECT {columns[-1]} FROM {table} WHERE {where}", keys
        ).fetchone()
        if existing and existing[0] != value:
            raise ValueError(f"Changed {table} definition; use a new ID/version")
        marks = ",".join("?" for _ in columns)
        self.db.execute(
            f"INSERT OR IGNORE INTO {table} VALUES ({marks})", (*keys, value)
        )

    def add_review(self, dataset, review_id, text):
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        key = (dataset, str(review_id))
        previous = self.db.execute(
            "SELECT text_hash FROM reviews WHERE dataset=? AND review_id=?", key
        ).fetchone()
        if previous and previous[0] != text_hash:
            raise ValueError("Review text changed; use a new dataset version")
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO texts VALUES (?,?)", (text_hash, text)
            )
            self.db.execute(
                "INSERT OR IGNORE INTO reviews VALUES (?,?,?)", (*key, text_hash)
            )
        return text_hash

    def completed(self, text_hash, recipe_id, start, end):
        return (
            self.db.execute(
                "SELECT 1 FROM windows WHERE text_hash=? AND recipe_id=? AND start=? AND end=?",
                (text_hash, recipe_id, start, end),
            ).fetchone()
            is not None
        )

    def split_point(self, text_hash, recipe_id, start, end):
        row = self.db.execute(
            "SELECT middle FROM splits WHERE text_hash=? AND recipe_id=? AND start=? AND end=?",
            (text_hash, recipe_id, start, end),
        ).fetchone()
        return row[0] if row else None

    def split(self, text_hash, recipe_id, start, end, middle):
        if not start < middle < end:
            raise ValueError("Split must be inside window")
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO splits VALUES (?,?,?,?,?)",
                (text_hash, recipe_id, start, end, middle),
            )

    def save(self, text_hash, recipe_id, start, end, payload, raw, worker):
        with self.db:
            cursor = self.db.execute(
                "INSERT OR IGNORE INTO windows(text_hash,recipe_id,start,end,request,response,worker) VALUES (?,?,?,?,?,?,?)",
                (
                    text_hash,
                    recipe_id,
                    start,
                    end,
                    canonical(payload),
                    canonical(raw),
                    worker,
                ),
            )
            if not cursor.rowcount:
                return
            definition = json.loads(
                self.db.execute(
                    "SELECT definition FROM recipes WHERE id=?", (recipe_id,)
                ).fetchone()[0]
            )
            for feature in definition["features"]:
                self.db.execute(
                    "INSERT INTO answers VALUES (?,?,?,?)",
                    (
                        cursor.lastrowid,
                        feature["id"],
                        feature["version"],
                        canonical(raw["answers"][feature["id"]]),
                    ),
                )

    def backup(self, path):
        """Create a consistent snapshot, including committed WAL contents."""
        with closing(sqlite3.connect(path)) as target:
            self.db.backup(target)
