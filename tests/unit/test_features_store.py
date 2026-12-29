"""Unit tests for the Parquet + DuckDB feature store (src/recsysup/features.py)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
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


def _write_raw(path: Path, *, reverse: bool = False, dup_id: bool = False) -> None:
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
            "reviewText": "word " * 1600,  # 8000 chars, 1600 words -> 2 windows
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
    if reverse:
        rows = list(reversed(rows))
    if dup_id:
        rows[0]["review_id"] = "same"
        rows[1]["review_id"] = "same"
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


def _setup_meta(tmp_path: Path) -> tuple[Path, Path, Path]:
    fjson = tmp_path / "movies.json"
    fjson.write_text(json.dumps(_make_schema()), encoding="utf-8")
    state = tmp_path / "movies.state.txt"
    state.write_text("Evaluate the movie review.\n", encoding="utf-8")
    meta = tmp_path / "model-metadata.json"
    meta.write_text(
        json.dumps({"weights_sha256": WEIGHTS_A, "llama_cpp_build": "b12676", "model_name": "clef-flash"}),
        encoding="utf-8",
    )
    return fjson, state, meta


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


def test_init_dataset_rejects_changed_raw_and_duplicates(tmp_path: Path):
    store = tmp_path / "store"
    raw = tmp_path / "movies.json.gz"
    _write_raw(raw)
    fstore.init_dataset(root=store, dataset_id="amazon-2014__movies_5core", raw_path=raw)

    # Re-initializing with identical raw succeeds
    fstore.init_dataset(root=store, dataset_id="amazon-2014__movies_5core", raw_path=raw)

    # Skipping SHA check on existing dataset with recorded SHA fails
    with pytest.raises(ValueError, match="skip-raw-sha"):
        fstore.init_dataset(
            root=store,
            dataset_id="amazon-2014__movies_5core",
            raw_path=raw,
            skip_raw_sha=True,
        )

    # Changed raw file under same dataset_id fails
    raw_rev = tmp_path / "movies_rev.json.gz"
    _write_raw(raw_rev, reverse=True)
    with pytest.raises(ValueError, match="changed"):
        fstore.init_dataset(root=store, dataset_id="amazon-2014__movies_5core", raw_path=raw_rev)

    # Duplicate review_id fails
    raw_dup = tmp_path / "movies_dup.json.gz"
    _write_raw(raw_dup, dup_id=True)
    with pytest.raises(ValueError, match="Duplicate review_id"):
        fstore.init_dataset(root=store, dataset_id="dup_ds", raw_path=raw_dup)


def test_end_to_end_ingest_views_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    store = tmp_path / "store"
    raw = tmp_path / "movies.json.gz"
    _write_raw(raw)
    fjson, state, meta = _setup_meta(tmp_path)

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
                "end": 37,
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
        recipe_name="core2",
        recipe_description="Genre work and preference pair",
    )
    assert r1["rows"] == 1
    assert r1["skipped"] is False
    assert r1["recipe_name"] == "core2"

    # Same run_id, identical content -> skipped cleanly
    r1_skip = fstore.ingest_run(
        root=store,
        dataset_id="amazon-2014__movies_5core",
        run_id="run-pre2012",
        out_dir=out1,
        features_json=fjson,
        state_file=state,
        model_metadata=meta,
        recipe_name="core2",
    )
    assert r1_skip["skipped"] is True

    # Same run_id, different content -> error (immutability)
    out1_mod = tmp_path / "out1_mod"
    _write_shard(
        out1_mod,
        "00000-t1-movies",
        [
            {
                "review_id": "0",
                "start": 0,
                "end": 37,
                "input_tokens": 120,
                "answers": {
                    "work_genre": {"drama": 0.1, "comedy": 0.8, "unknown": 0.1},
                    "preference_genre": {"seeks": 0.7, "avoids": 0.1, "unknown": 0.2},
                },
            }
        ],
    )
    with pytest.raises(ValueError, match="different content_sha256"):
        fstore.ingest_run(
            root=store,
            dataset_id="amazon-2014__movies_5core",
            run_id="run-pre2012",
            out_dir=out1_mod,
            features_json=fjson,
            state_file=state,
            model_metadata=meta,
            recipe_name="core2",
        )

    # Same run_id, different recipe -> error
    meta_b = tmp_path / "meta_b.json"
    meta_b.write_text(json.dumps({"weights_sha256": WEIGHTS_B, "llama_cpp_build": "b12676"}), encoding="utf-8")
    with pytest.raises(ValueError, match="already assigned"):
        fstore.ingest_run(
            root=store,
            dataset_id="amazon-2014__movies_5core",
            run_id="run-pre2012",
            out_dir=out1,
            features_json=fjson,
            state_file=state,
            model_metadata=meta_b,
            recipe_name="core2",
        )

    # Renaming an existing recipe -> error (immutable alias)
    with pytest.raises(ValueError, match="already named"):
        fstore.ingest_run(
            root=store,
            dataset_id="amazon-2014__movies_5core",
            run_id="run-pre2012",
            out_dir=out1,
            features_json=fjson,
            state_file=state,
            model_metadata=meta,
            recipe_name="core2-renamed",
        )

    # Different recipe_name with different recipe under same run_id -> error
    with pytest.raises(ValueError, match="already exists with"):
        fstore.ingest_run(
            root=store,
            dataset_id="amazon-2014__movies_5core",
            run_id="run-pre2012",
            out_dir=out1,
            features_json=fjson,
            state_file=state,
            model_metadata=meta_b,
            recipe_name="core2-alt",
        )

    # Verify criteria_json reconstructs exact prompt_sha256 and variant_name alias
    variants = pq.read_table(store / "registry" / "variants.parquet").to_pylist()
    for v in variants:
        assert v["variant_name"] == f"{v['feature_id']}@core2"
        rebuilt_sha = fstore.compute_prompt_sha256(
            {
                "type": v["prompt_type"],
                "instructions": v["prompt_instructions"],
                "criteria": json.loads(v["criteria_json"]),
            }
        )
        assert rebuilt_sha == v["prompt_sha256"]
    recipes = pq.read_table(store / "registry" / "recipes.parquet").to_pylist()
    assert recipes[0]["description"] == "Genre work and preference pair"

    # dry-run before run 2: 2012 multi-window review (1600 words -> 2 windows) is missing
    dry_txt = fstore.format_dry_run(store, dataset="movies", before=2013, recipe="core2")
    assert "Missing reviews:            1" in dry_txt
    assert "Estimated windows:          2" in dry_txt
    dry_by_alias = fstore.format_dry_run(store, dataset="movies", before=2013, variant="work_genre@core2")
    assert "work_genre@core2" in dry_by_alias
    assert "Missing reviews:            1" in dry_by_alias

    # run 2: review 1 (2012, 2 windows: [0, 6000) and [6000, 8000)) -> same variant_id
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
                    "preference_genre": {"seeks": 0.7, "avoids": 0.0, "unknown": 0.3},
                },
            },
            {
                "review_id": "1",
                "start": 6000,
                "end": 8013,
                "input_tokens": 500,
                "answers": {
                    "work_genre": {"drama": 0.1, "comedy": 0.8, "unknown": 0.1},
                    "preference_genre": {"seeks": 0.05, "avoids": 0.0, "unknown": 0.95},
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
        recipe_name="core2",
    )
    assert r2["recipe_id"] == r1["recipe_id"]
    assert r2["rows"] == 2

    # Partial overlap across runs ([7400, 8000) overlaps [6000, 8013)) must fail
    out_partial = tmp_path / "out_partial"
    _write_shard(
        out_partial,
        "00002-tL2-movies",
        [
            {
                "review_id": "1",
                "start": 7400,
                "end": 8000,
                "input_tokens": 200,
                "answers": {
                    "work_genre": {"drama": 0.5, "comedy": 0.4, "unknown": 0.1},
                    "preference_genre": {"seeks": 0.2, "avoids": 0.2, "unknown": 0.6},
                },
            }
        ],
    )
    with pytest.raises(ValueError, match="overlaps an existing run"):
        fstore.ingest_run(
            root=store,
            dataset_id="amazon-2014__movies_5core",
            run_id="run-partial",
            out_dir=out_partial,
            features_json=fjson,
            state_file=state,
            model_metadata=meta,
            recipe_name="core2",
        )

    # Orphan uncommitted Parquet file must NOT appear in v_values
    vid_wg = fstore.compute_variant_id(recipe_id=r1["recipe_id"], feature_id="work_genre")
    orphan = (
        store
        / "amazon-2014__movies_5core"
        / "values"
        / "feature=work_genre"
        / f"variant={vid_wg}"
        / "run=uncommitted-crash.parquet"
    )
    pq.write_table(
        pq.read_table(orphan.parent / "run=run-pre2012.parquet"),
        orphan,
    )

    # Add a second dataset sharing the exact same recipe to verify list --dataset counts
    raw_books = tmp_path / "books.json.gz"
    _write_raw(raw_books)
    fstore.init_dataset(root=store, dataset_id="amazon-2014__books_5core", raw_path=raw_books)
    fstore.ingest_run(
        root=store,
        dataset_id="amazon-2014__books_5core",
        run_id="books-run-1",
        out_dir=out1,
        features_json=fjson,
        state_file=state,
        model_metadata=meta,
        recipe_name="core2",
    )

    # Check DuckDB views directly
    fstore.rebuild_catalog(store)
    con = duckdb.connect(str(store / "catalog.duckdb"), read_only=True)
    try:
        assert (
            con.execute(
                "SELECT COUNT(*) FROM v_values WHERE dataset_id='amazon-2014__movies_5core'"
            ).fetchone()[0]
            == 6
        )
        rv_pref = con.execute(
            "SELECT n_windows, top_label, top_prob, p_unknown, input_tokens FROM v_review_values "
            "WHERE dataset_id='amazon-2014__movies_5core' AND feature='preference_genre' AND review_id='1'"
        ).fetchone()
        assert rv_pref[0] == 2
        assert rv_pref[1] == "seeks"
        assert rv_pref[2] == pytest.approx(0.7)
        assert rv_pref[3] == pytest.approx(0.3)  # same window as top_prob (consistent!)
        assert rv_pref[2] + rv_pref[3] <= 1.0 + 1e-6
        assert rv_pref[4] == 2000
    finally:
        con.close()

    # list --dataset movies counts only 2 movie runs, not 3 total
    assert cli.main(["features", "--root", str(store), "list", "--dataset", "movies"]) == 0
    list_out = capsys.readouterr().out
    assert "work_genre" in list_out
    for line in list_out.splitlines():
        if "work_genre" in line:
            assert line.strip().endswith("2")

    assert cli.main(["features", "--root", str(store), "status", "--dataset", "movies", "--before", "2013"]) == 0
    status_out = capsys.readouterr().out
    assert "Eligible:          2" in status_out
    assert "Blank:             1" in status_out
    assert "100.0%" in status_out

    assert cli.main(["features", "--root", str(store), "status", "--dataset", "movies", "--review", "1"]) == 0
    rev_out = capsys.readouterr().out
    assert "seeks" in rev_out and "0.300" in rev_out


def test_ingest_validation_rejects_bad_rows(tmp_path: Path):
    store = tmp_path / "store"
    raw = tmp_path / "movies.json.gz"
    _write_raw(raw)
    fjson, state, meta = _setup_meta(tmp_path)
    fstore.init_dataset(root=store, dataset_id="amazon-2014__movies_5core", raw_path=raw)

    def _run_bad(name: str, row: dict, match: str) -> None:
        out = tmp_path / name
        _write_shard(out, "00000-t1-movies", [row])
        with pytest.raises(ValueError, match=match):
            fstore.ingest_run(
                root=store,
                dataset_id="amazon-2014__movies_5core",
                run_id=name,
                out_dir=out,
                features_json=fjson,
                state_file=state,
                model_metadata=meta,
            )

    good_ans = {
        "work_genre": {"drama": 0.8, "comedy": 0.1, "unknown": 0.1},
        "preference_genre": {"seeks": 0.7, "avoids": 0.1, "unknown": 0.2},
    }
    _run_bad("bad_rid", {"review_id": "999", "start": 0, "end": 10, "input_tokens": 5, "answers": good_ans}, "Unknown review_id")
    _run_bad("blank_rid", {"review_id": "2", "start": 0, "end": 1, "input_tokens": 5, "answers": good_ans}, "blank review_id")
    _run_bad("neg_start", {"review_id": "0", "start": -5, "end": 10, "input_tokens": 5, "answers": good_ans}, "Invalid window span")
    _run_bad("past_end", {"review_id": "0", "start": 0, "end": 9999, "input_tokens": 5, "answers": good_ans}, "Invalid window span")
    _run_bad("neg_tok", {"review_id": "0", "start": 0, "end": 10, "input_tokens": -1, "answers": good_ans}, "Negative input_tokens")
    _run_bad("incomplete", {"review_id": "0", "start": 0, "end": 30, "input_tokens": 5, "answers": good_ans}, "Incomplete or gapped")

    # Duplicate feature_id in schema JSON
    dup_schema = _make_schema()
    dup_schema["features"].append(dup_schema["features"][0])
    dup_json = tmp_path / "dup.json"
    dup_json.write_text(json.dumps(dup_schema), encoding="utf-8")
    out_dup_feat = tmp_path / "out_dup_feat"
    _write_shard(out_dup_feat, "00000-t1-movies", [{"review_id": "0", "start": 0, "end": 37, "input_tokens": 5, "answers": good_ans}])
    with pytest.raises(ValueError, match="Duplicate feature_id"):
        fstore.ingest_run(
            root=store,
            dataset_id="amazon-2014__movies_5core",
            run_id="dup_feat_run",
            out_dir=out_dup_feat,
            features_json=dup_json,
            state_file=state,
            model_metadata=meta,
        )

    # Mixed legacy_recipe_id across shards in one run
    out_mixed = tmp_path / "out_mixed"
    _write_shard(out_mixed, "00000-t1-movies", [{"review_id": "0", "start": 0, "end": 37, "input_tokens": 5, "answers": good_ans}], recipe_id="rec1")
    _write_shard(
        out_mixed,
        "00001-tL2-movies",
        [{"review_id": "1", "start": 0, "end": 8013, "input_tokens": 5, "answers": good_ans}],
        recipe_id="rec2",
    )
    with pytest.raises(ValueError, match="Mixed legacy_recipe_id"):
        fstore.ingest_run(
            root=store,
            dataset_id="amazon-2014__movies_5core",
            run_id="mixed_leg_run",
            out_dir=out_mixed,
            features_json=fjson,
            state_file=state,
            model_metadata=meta,
        )
    _run_bad(
        "bad_opt",
        {
            "review_id": "0",
            "start": 0,
            "end": 10,
            "input_tokens": 5,
            "answers": {
                "work_genre": {"bad": 1.0, "comedy": 0.0, "unknown": 0.0},
                "preference_genre": good_ans["preference_genre"],
            },
        },
        "Option mismatch",
    )
    _run_bad(
        "oob_prob",
        {
            "review_id": "0",
            "start": 0,
            "end": 10,
            "input_tokens": 5,
            "answers": {
                "work_genre": {"drama": 1.2, "comedy": -0.2, "unknown": 0.0},
                "preference_genre": good_ans["preference_genre"],
            },
        },
        r"out of \[0, 1\]",
    )


def test_dry_run_ambiguity_and_new_flag(tmp_path: Path):
    store = tmp_path / "store"
    raw = tmp_path / "movies.json.gz"
    _write_raw(raw)
    fjson, state, meta = _setup_meta(tmp_path)
    meta_b = tmp_path / "meta_b.json"
    meta_b.write_text(json.dumps({"weights_sha256": WEIGHTS_B, "llama_cpp_build": "b12676"}), encoding="utf-8")
    fstore.init_dataset(root=store, dataset_id="amazon-2014__movies_5core", raw_path=raw)

    out1 = tmp_path / "out1"
    _write_shard(
        out1,
        "00000-t1-movies",
        [
            {
                "review_id": "0",
                "start": 0,
                "end": 37,
                "input_tokens": 120,
                "answers": {
                    "work_genre": {"drama": 0.8, "comedy": 0.1, "unknown": 0.1},
                    "preference_genre": {"seeks": 0.7, "avoids": 0.1, "unknown": 0.2},
                },
            }
        ],
    )
    fstore.ingest_run(
        root=store, dataset_id="amazon-2014__movies_5core", run_id="rA",
        out_dir=out1, features_json=fjson, state_file=state, model_metadata=meta, recipe_name="genre-a",
    )
    fstore.ingest_run(
        root=store, dataset_id="amazon-2014__movies_5core", run_id="rB",
        out_dir=out1, features_json=fjson, state_file=state, model_metadata=meta_b, recipe_name="genre-b",
    )

    with pytest.raises(ValueError, match="Ambiguous feature"):
        fstore.format_dry_run(store, dataset="movies", before=2013, feature="work_genre")
    with pytest.raises(ValueError, match="Unknown variant"):
        fstore.format_dry_run(store, dataset="movies", before=2013, variant="deadbeef")

    txt = fstore.format_dry_run(store, dataset="movies", before=2013, feature="brand_new", new=True)
    assert "(new)" in txt
    assert "Missing reviews:            2" in txt

    # Partial pack sync: deleting one of two feature files for genre-a makes dry-run --recipe genre-a report 0 done
    vid_pref = next(
        v["variant_id"]
        for v in pq.read_table(store / "registry" / "variants.parquet").to_pylist()
        if v["variant_name"] == "preference_genre@genre-a"
    )
    (
        store
        / "amazon-2014__movies_5core"
        / "values"
        / "feature=preference_genre"
        / f"variant={vid_pref}"
        / "run=rA.parquet"
    ).unlink()
    fstore.rebuild_catalog(store)
    pack_txt = fstore.format_dry_run(store, dataset="movies", before=2013, recipe="genre-a")
    assert "Already done:               0" in pack_txt
    assert "Missing reviews:            2" in pack_txt


def test_random_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    store = tmp_path / "store"
    raw = tmp_path / "movies.json.gz"
    _write_raw(raw)
    fjson, state, meta = _setup_meta(tmp_path)
    fstore.init_dataset(root=store, dataset_id="amazon-2014__movies_5core", raw_path=raw)
    out1 = tmp_path / "out1"
    _write_shard(
        out1,
        "00000-t1-movies",
        [
            {
                "review_id": "0",
                "start": 0,
                "end": 37,
                "input_tokens": 120,
                "answers": {
                    "work_genre": {"drama": 0.8, "comedy": 0.1, "unknown": 0.1},
                    "preference_genre": {"seeks": 0.7, "avoids": 0.1, "unknown": 0.2},
                },
            }
        ],
    )
    fstore.ingest_run(
        root=store, dataset_id="amazon-2014__movies_5core", run_id="r1",
        out_dir=out1, features_json=fjson, state_file=state, model_metadata=meta, recipe_name="core2",
    )

    assert cli.main(["features", "--root", str(store), "random", "--seed", "0"]) == 0
    out_any = capsys.readouterr().out
    assert "A wonderful drama film." in out_any
    assert "rating=5.0/5" in out_any
    assert "work_genre@core2" in out_any
    assert "preference_genre@core2" in out_any

    # Second recipe on same feature: --name without @ shows all variants (no ambiguity error)
    meta_b = tmp_path / "meta_b.json"
    meta_b.write_text(json.dumps({"weights_sha256": WEIGHTS_B, "llama_cpp_build": "b12676"}), encoding="utf-8")
    fstore.ingest_run(
        root=store, dataset_id="amazon-2014__movies_5core", run_id="r2",
        out_dir=out1, features_json=fjson, state_file=state, model_metadata=meta_b, recipe_name="core2-alt",
    )
    assert cli.main(["features", "--root", str(store), "random", "--name", "work_genre", "--seed", "0"]) == 0
    out_named = capsys.readouterr().out
    assert "work_genre@core2" in out_named
    assert "work_genre@core2-alt" in out_named
    assert "█" in out_named
    assert "0.800" in out_named

    # Narrowing with --recipe keeps only that recipe
    assert cli.main(["features", "--root", str(store), "random", "--name", "work_genre", "--recipe", "core2", "--seed", "0"]) == 0
    out_rec = capsys.readouterr().out
    assert "work_genre@core2 " in out_rec
    assert "work_genre@core2-alt" not in out_rec


def test_export_npz_roundtrip(tmp_path: Path):
    import numpy as np

    store = tmp_path / "store"
    raw = tmp_path / "movies.json.gz"
    _write_raw(raw)
    fjson, state, meta = _setup_meta(tmp_path)
    fstore.init_dataset(root=store, dataset_id="amazon-2014__movies_5core", raw_path=raw)
    out1 = tmp_path / "out1"
    _write_shard(
        out1,
        "00000-t1-movies",
        [
            {
                "review_id": "0",
                "start": 0,
                "end": 37,
                "input_tokens": 120,
                "answers": {
                    "work_genre": {"drama": 0.8, "comedy": 0.1, "unknown": 0.1},
                    "preference_genre": {"seeks": 0.7, "avoids": 0.1, "unknown": 0.2},
                },
            }
        ],
    )
    fstore.ingest_run(
        root=store, dataset_id="amazon-2014__movies_5core", run_id="r1",
        out_dir=out1, features_json=fjson, state_file=state, model_metadata=meta, recipe_name="core2",
    )
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    (split_dir / "train.tsv").write_text("user\titem\ttime\treview_id\nu1\ti1\t1320000000\t0\n", encoding="utf-8")
    (split_dir / "valid.tsv").write_text("user\titem\ttime\treview_id\n", encoding="utf-8")
    (split_dir / "test.tsv").write_text("user\titem\ttime\treview_id\n", encoding="utf-8")

    npz_path = tmp_path / "core2.npz"
    res = fstore.export_npz(
        root=store, dataset="movies", split_dir=split_dir, out=npz_path, recipes=["core2"]
    )
    assert res["reviews"] == 1
    assert res["windows"] == 1
    assert res["features"] == 2
    assert res["collapsed_reviews"] == 0
    with np.load(npz_path, allow_pickle=False) as d:
        assert list(d["feature_ids"]) == ["preference_genre", "work_genre"]
        assert d["values"].shape == (1, 2, 3)
        assert d["values"][0, 1, 1] == pytest.approx(0.8)  # sorted: comedy, drama, unknown
