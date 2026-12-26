"""Unit tests for the Parquet + DuckDB feature store (src/recsysup/features.py)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import duckdb
import pytest

from recsysup import cli
from recsysup import features as fstore

WEIGHTS_A = "a" * 64
WEIGHTS_B = "b" * 64


def _make_schema() -> dict:
    return {
        "features": [
            {
                "id": "work_genre",
                "version": 1,
                "description": "Primary genre.",
                "question": {
                    "type": "choice",
                    "instructions": "What is the genre?",
                    "criteria": {
                        "drama": "Drama film.",
                        "comedy": "Comedy film.",
                        "unknown": "No cue.",
                    },
                },
            },
            {
                "id": "preference_genre",
                "version": 2,
                "description": "User preference for genre.",
                "question": {
                    "type": "choice",
                    "instructions": "Does the reviewer like the genre?",
                    "criteria": {
                        "seeks": "Likes it.",
                        "avoids": "Dislikes it.",
                        "unknown": "No cue.",
                    },
                },
            },
        ]
    }


def _write_raw(path: Path) -> None:
    rows = [
        {
            "reviewerID": "u1",
            "asin": "i1",
            "overall": 5.0,
            "unixReviewTime": 1320000000,  # 2011
            "summary": "Great",
            "reviewText": "A wonderful drama film.",
        },
        {
            "reviewerID": "u2",
            "asin": "i2",
            "overall": 3.0,
            "unixReviewTime": 1350000000,  # 2012
            "summary": "Long",
            "reviewText": "word " * 1600,  # multi-window (>1500 words)
        },
        {
            "reviewerID": "u3",
            "asin": "i3",
            "overall": 4.0,
            "unixReviewTime": 1351000000,  # 2012
            "summary": "Empty",
            "reviewText": "   ",  # blank
        },
        {
            "reviewerID": "u4",
            "asin": "i4",
            "overall": 2.0,
            "unixReviewTime": 1360000000,  # 2013
            "summary": "Late",
            "reviewText": "Post cutoff review.",
        },
    ]
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _write_shard(out_dir: Path, shard_name: str, rows: list[dict], recipe_id: str = "leg123") -> None:
    shard_dir = out_dir / shard_name
    shard_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(shard_dir / "answers.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "meta": {
                        "unit": shard_name,
                        "recipe_id": recipe_id,
                        "model_id": "clef-flash-test",
                    }
                }
            )
            + "\n"
        )
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def test_hash_formulas_invariance_and_sensitivity():
    schema = _make_schema()
    questions = {
        f["id"]: {k: f["question"][k] for k in ("type", "instructions", "criteria")}
        for f in schema["features"]
    }
    base = fstore.compute_recipe_id(
        backend="jev-systemone",
        model_weights_sha256=WEIGHTS_A,
        runtime_version="llama.cpp-b12676",
        decoding={"mode": "systemone_logits"},
        state_prefix="State text.\n",
        state_wrapper="\n<review>\n{text}\n</review>",
        segmentation={"strategy": "contiguous-word-windows-overflow-character-bisection-v1", "max_words": 1500},
        questions=questions,
    )
    # Different key order and uppercase hex produce identical recipe_id
    reordered = {k: questions[k] for k in reversed(list(questions))}
    same = fstore.compute_recipe_id(
        backend="jev-systemone",
        model_weights_sha256=WEIGHTS_A.upper(),
        runtime_version="llama.cpp-b12676",
        decoding={"mode": "systemone_logits"},
        state_prefix="State text.\n",
        state_wrapper="\n<review>\n{text}\n</review>",
        segmentation={"max_words": 1500, "strategy": "contiguous-word-windows-overflow-character-bisection-v1"},
        questions=reordered,
    )
    assert base == same

    # Different model weights -> different recipe_id, same prompt_sha256
    diff_model = fstore.compute_recipe_id(
        backend="jev-systemone",
        model_weights_sha256=WEIGHTS_B,
        runtime_version="llama.cpp-b12676",
        decoding={"mode": "systemone_logits"},
        state_prefix="State text.\n",
        state_wrapper="\n<review>\n{text}\n</review>",
        segmentation={"strategy": "contiguous-word-windows-overflow-character-bisection-v1", "max_words": 1500},
        questions=questions,
    )
    assert diff_model != base
    assert fstore.compute_prompt_sha256(questions["work_genre"]) == fstore.compute_prompt_sha256(
        {"type": "choice", "instructions": "What is the genre?", "criteria": {"unknown": "No cue.", "comedy": "Comedy film.", "drama": "Drama film."}}
    )
    assert fstore.compute_variant_id(recipe_id=base, feature_id="work_genre") != fstore.compute_variant_id(
        recipe_id=diff_model, feature_id="work_genre"
    )

    # Changing sibling question changes recipe_id and variant_id of work_genre
    edited_q = {k: dict(v) for k, v in questions.items()}
    edited_q["preference_genre"]["instructions"] = "Modified wording."
    diff_sibling = fstore.compute_recipe_id(
        backend="jev-systemone",
        model_weights_sha256=WEIGHTS_A,
        runtime_version="llama.cpp-b12676",
        decoding={"mode": "systemone_logits"},
        state_prefix="State text.\n",
        state_wrapper="\n<review>\n{text}\n</review>",
        segmentation={"strategy": "contiguous-word-windows-overflow-character-bisection-v1", "max_words": 1500},
        questions=edited_q,
    )
    assert diff_sibling != base
    assert fstore.compute_variant_id(recipe_id=base, feature_id="work_genre") != fstore.compute_variant_id(
        recipe_id=diff_sibling, feature_id="work_genre"
    )


def test_end_to_end_ingest_views_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    store = tmp_path / "store"
    raw = tmp_path / "movies.json.gz"
    _write_raw(raw)
    fjson = tmp_path / "movies.json"
    fjson.write_text(json.dumps(_make_schema()), encoding="utf-8")
    state = tmp_path / "movies.state.txt"
    state.write_text("Evaluate the movie review.\n", encoding="utf-8")
    meta = tmp_path / "model-metadata.json"
    meta.write_text(json.dumps({"weights_sha256": WEIGHTS_A, "llama_cpp_build": "b12676", "model_name": "clef-flash"}), encoding="utf-8")

    # init-dataset
    res = fstore.init_dataset(
        root=store,
        dataset_id="amazon-2014__movies_5core",
        raw_path=raw,
        description="Amazon Movies 2014",
    )
    assert res["total_reviews"] == 4
    assert res["blank_reviews"] == 1
    assert res["eligible_reviews"] == 3

    # run 1: review 0 (2011)
    out1 = tmp_path / "out1"
    _write_shard(
        out1,
        "00000-t1-movies",
        [
            {
                "review_id": "0",
                "start": 0,
                "end": 30,
                "input_tokens": 120,
                "answers": {
                    "work_genre": {"drama": 0.8, "comedy": 0.1, "unknown": 0.1},
                    "preference_genre": {"seeks": 0.7, "avoids": 0.1, "unknown": 0.2},
                },
            }
        ],
    )
    r1 = fstore.ingest_run(
        root=store,
        dataset_id="amazon-2014__movies_5core",
        run_id="run-pre2012",
        out_dir=out1,
        features_json=fjson,
        state_file=state,
        model_metadata=meta,
        pack_name="core2",
    )
    assert r1["rows"] == 1

    # dry-run before run 2: 2012 multi-window review (1600 words -> 2 windows) is missing
    dry_txt = fstore.format_dry_run(store, dataset="movies", before=2013, pack="core2")
    assert "Eligible reviews:" in dry_txt
    assert "Missing reviews:            1" in dry_txt
    assert "Estimated windows:          2" in dry_txt

    # run 2: review 1 (2012, 2 windows) -> same variant_id
    out2 = tmp_path / "out2"
    _write_shard(
        out2,
        "00001-tL2-movies",
        [
            {
                "review_id": "1",
                "start": 0,
                "end": 6000,
                "input_tokens": 1500,
                "answers": {
                    "work_genre": {"drama": 0.6, "comedy": 0.3, "unknown": 0.1},
                    "preference_genre": {"seeks": 0.2, "avoids": 0.2, "unknown": 0.6},
                },
            },
            {
                "review_id": "1",
                "start": 6000,
                "end": 8000,
                "input_tokens": 500,
                "answers": {
                    "work_genre": {"drama": 0.1, "comedy": 0.8, "unknown": 0.1},
                    "preference_genre": {"seeks": 0.1, "avoids": 0.1, "unknown": 0.8},
                },
            },
        ],
    )
    r2 = fstore.ingest_run(
        root=store,
        dataset_id="amazon-2014__movies_5core",
        run_id="run-fill2012",
        out_dir=out2,
        features_json=fjson,
        state_file=state,
        model_metadata=meta,
        pack_name="core2",
    )
    assert r2["recipe_id"] == r1["recipe_id"]
    assert r2["rows"] == 2

    # Idempotent re-ingest of run 2 succeeds
    r2_again = fstore.ingest_run(
        root=store,
        dataset_id="amazon-2014__movies_5core",
        run_id="run-fill2012",
        out_dir=out2,
        features_json=fjson,
        state_file=state,
        model_metadata=meta,
        pack_name="core2",
    )
    assert r2_again["rows"] == 2

    # Overlapping window under a different run_id must fail
    out_dup = tmp_path / "out_dup"
    _write_shard(
        out_dup,
        "00000-t1-movies",
        [
            {
                "review_id": "0",
                "start": 0,
                "end": 30,
                "input_tokens": 120,
                "answers": {
                    "work_genre": {"drama": 0.8, "comedy": 0.1, "unknown": 0.1},
                    "preference_genre": {"seeks": 0.7, "avoids": 0.1, "unknown": 0.2},
                },
            }
        ],
    )
    with pytest.raises(ValueError, match="overlaps an existing run"):
        fstore.ingest_run(
            root=store,
            dataset_id="amazon-2014__movies_5core",
            run_id="run-overlap",
            out_dir=out_dup,
            features_json=fjson,
            state_file=state,
            model_metadata=meta,
            pack_name="core2",
        )

    # Check DuckDB views directly
    fstore.rebuild_catalog(store)
    con = duckdb.connect(str(store / "catalog.duckdb"), read_only=True)
    try:
        assert con.execute("SELECT COUNT(*) FROM v_values").fetchone()[0] == 6  # 3 windows * 2 features
        rv = con.execute(
            "SELECT n_windows, top_label, p_unknown, input_tokens FROM v_review_values "
            "WHERE feature='work_genre' AND review_id='1'"
        ).fetchone()
        assert rv[0] == 2
        assert rv[1] == "drama"  # longest window (6000 chars > 2000 chars)
        assert rv[2] == pytest.approx(0.1)
        assert rv[3] == 2000
        rv_pref = con.execute(
            "SELECT p_unknown FROM v_review_values WHERE feature='preference_genre' AND review_id='1'"
        ).fetchone()
        assert rv_pref[0] == pytest.approx((0.6 * 6000 + 0.8 * 2000) / 8000)
    finally:
        con.close()

    # Check CLI commands
    assert cli.main(["features", "--root", str(store), "list"]) == 0
    list_out = capsys.readouterr().out
    assert "work_genre" in list_out and "core2" in list_out

    assert cli.main(["features", "--root", str(store), "status", "--dataset", "movies", "--before", "2013"]) == 0
    status_out = capsys.readouterr().out
    assert "Eligible:          2" in status_out
    assert "Blank:             1" in status_out
    assert "100.0%" in status_out

    assert cli.main(["features", "--root", str(store), "status", "--dataset", "movies", "--review", "1"]) == 0
    rev_out = capsys.readouterr().out
    assert "drama" in rev_out and "2" in rev_out
