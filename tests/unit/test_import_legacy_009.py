"""Legacy 009 import: native per-window answers move unchanged into store v1."""

import hashlib
import importlib.util
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "import_legacy_009.py"
spec = importlib.util.spec_from_file_location("import_legacy_009", SCRIPT)
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)

QUESTION = {
    "type": "noul",
    "instructions": "Q?",
    "criteria": {"true": "Y", "false": "N"},
}


def make_legacy(path, texts):
    recipe = {
        "features": [{"id": "a", "description": "A"}, {"id": "b", "description": "B"}],
        "questions": {"a": QUESTION, "b": QUESTION},
        "runtime_identity": {"model": "test"},
    }
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE results (row_id INTEGER PRIMARY KEY, labels TEXT, subject TEXT, chunks TEXT, text_sha256 TEXT)"
        )
        db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO metadata VALUES ('recipe', ?)", (json.dumps(recipe),))
        for row_id, text in enumerate(texts):
            chunks = [
                {
                    "start": 0,
                    "end": len(text),
                    "completed_utc": "2026-11-27T00:00:00+00:00",
                    "native_answers": {
                        "a": {"type": "noul", "noul": 0.25},
                        "b": {"type": "noul", "noul": 0.75},
                    },
                }
            ]
            db.execute(
                "INSERT INTO results VALUES (?,?,?,?,?)",
                (
                    row_id,
                    "[]",
                    "unclear",
                    json.dumps(chunks),
                    hashlib.sha256(text.encode()).hexdigest(),
                ),
            )
        db.commit()


def write_input(path, texts):
    path.write_text(
        "\n".join(json.dumps({"row_id": i, "text": t}) for i, t in enumerate(texts))
        + "\n"
    )


def test_import_keeps_native_answers_and_offsets(tmp_path):
    make_legacy(tmp_path / "legacy.sqlite", ["good", "fine"])
    write_input(tmp_path / "input.jsonl", ["good", "fine"])
    code = legacy.main(
        [
            "--legacy",
            str(tmp_path / "legacy.sqlite"),
            "--input",
            str(tmp_path / "input.jsonl"),
            "--dataset",
            "toy-v1",
            "--output",
            str(tmp_path / "out.sqlite"),
        ]
    )
    assert code == 0
    with closing(sqlite3.connect(tmp_path / "out.sqlite")) as db:
        assert db.execute(
            "SELECT review_id FROM reviews ORDER BY review_id"
        ).fetchall() == [("0",), ("1",)]
        assert db.execute("SELECT start, end FROM windows ORDER BY id").fetchall() == [
            (0, 4),
            (0, 4),
        ]
        values = db.execute(
            "SELECT feature_id, value FROM answers ORDER BY window_id, feature_id"
        ).fetchall()
        assert [json.loads(v)["noul"] for _, v in values] == [0.25, 0.75, 0.25, 0.75]
        model = db.execute("SELECT model_id FROM recipes").fetchone()[0]
    assert model == legacy.MODEL_ID


def test_changed_input_text_is_rejected(tmp_path):
    make_legacy(tmp_path / "legacy.sqlite", ["good"])
    write_input(tmp_path / "input.jsonl", ["edited"])
    with pytest.raises(ValueError, match="hash mismatch"):
        legacy.main(
            [
                "--legacy",
                str(tmp_path / "legacy.sqlite"),
                "--input",
                str(tmp_path / "input.jsonl"),
                "--dataset",
                "toy-v1",
                "--output",
                str(tmp_path / "out.sqlite"),
            ]
        )
