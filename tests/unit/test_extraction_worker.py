"""Unit tests for src/recsysup/extraction/worker.py."""

from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path

import pytest

from recsysup import features as fstore
from recsysup.extraction import worker
from recsysup.extraction.store import Store


def _sample_features() -> list[dict]:
    return [
        {
            "id": "work_genre",
            "version": 1,
            "description": "Genre",
            "question": {
                "type": "choice",
                "instructions": "Pick genre",
                "criteria": {
                    "drama": "Drama",
                    "comedy": "Comedy",
                    "unknown": "Not stated",
                },
            },
        },
        {
            "id": "work_has_twist",
            "version": 1,
            "description": "Plot twist",
            "question": {
                "type": "noul",
                "instructions": "Has twist?",
                "criteria": {"true": "Yes", "false": "No"},
            },
        },
        {
            "id": "work_pacing",
            "version": 1,
            "description": "Pacing",
            "question": {
                "type": "score",
                "instructions": "Rate pacing",
                "criteria": ["slow", "medium", "fast"],
            },
        },
    ]


def _write_raw_and_init(tmp_path: Path) -> tuple[Path, Path]:
    store_root = tmp_path / "store"
    raw = tmp_path / "reviews.jsonl.gz"
    rows = [
        {
            "review_id": "r1",
            "reviewerID": "u1",
            "asin": "i1",
            "overall": 5,
            "unixReviewTime": 1300000000,
            "summary": "Great",
            "reviewText": "Fast pacing and funny twist.",
        },
        {
            "review_id": "r2",
            "reviewerID": "u2",
            "asin": "i2",
            "overall": 3,
            "unixReviewTime": 1350000000,
            "summary": "Okay",
            "reviewText": "Slow drama with no twist.",
        },
    ]
    with gzip.open(raw, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    fstore.init_dataset(root=store_root, dataset_id="ds-test", raw_path=raw)
    return store_root, raw


def test_export_all_question_types_roundtrip_into_feature_store(tmp_path: Path):
    store_root, _ = _write_raw_and_init(tmp_path)
    feats = _sample_features()
    features_json = tmp_path / "features.json"
    features_json.write_text(json.dumps({"features": feats}), encoding="utf-8")
    state_file = tmp_path / "state.txt"
    state_file.write_text("Analyze the movie review.", encoding="utf-8")
    meta_file = tmp_path / "model-metadata.json"
    meta_file.write_text(
        json.dumps(
            {
                "weights_sha256": "a" * 64,
                "llama_cpp_build": "b12676",
                "model_name": "clef-test",
            }
        ),
        encoding="utf-8",
    )

    shard = tmp_path / "00000-n.jsonl"
    text_r1 = fstore.format_raw_review_text(
        {"summary": "Great", "reviewText": "Fast pacing and funny twist."}
    )[0]
    text_r2 = fstore.format_raw_review_text(
        {"summary": "Okay", "reviewText": "Slow drama with no twist."}
    )[0]
    shard.write_text(
        json.dumps({"review_id": "r1", "text": text_r1})
        + "\n"
        + json.dumps({"review_id": "r2", "text": text_r2})
        + "\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "shard.sqlite"
    with Store(db_path) as st:
        recipe_id = st.register("clef-test", {"weights_sha256": "a" * 64}, feats, {})
        for rid, txt in (("r1", text_r1), ("r2", text_r2)):
            th = st.add_review("ds-test", rid, txt)
            raw_resp = {
                "model": "clef-test",
                "usage": {"input_tokens": 42},
                "answers": {
                    "work_genre": {
                        "type": "choice",
                        "choice": "comedy",
                        "probabilities": {
                            "drama": 0.2,
                            "comedy": 0.7,
                            "unknown": 0.1,
                        },
                    },
                    "work_has_twist": {"type": "noul", "noul": 0.8},
                    "work_pacing": {
                        "type": "score",
                        "score": 1.4,
                        "legend": {"0": "slow", "1": "medium", "2": "fast"},
                        "probabilities": {"0": 0.1, "1": 0.4, "2": 0.5},
                    },
                },
            }
            st.save(th, recipe_id, 0, len(txt), {"state": txt}, raw_resp, "w1")

    out_dir = tmp_path / "out"
    ans_path = out_dir / "00000-n" / "answers.jsonl.gz"
    meta = worker.export_shard_answers(
        db_path,
        dataset="ds-test",
        recipe_id=recipe_id,
        shard_path=shard,
        out_path=ans_path,
        meta={"worker": "w1", "model_id": "clef-test"},
    )
    assert meta["reviews"] == 2
    assert meta["windows"] == 2

    ing = fstore.ingest_run(
        root=store_root,
        dataset_id="ds-test",
        run_id="r-test-1",
        out_dir=out_dir,
        features_json=features_json,
        state_file=state_file,
        model_metadata=meta_file,
        recipe_name="pack3",
        shard_suffix="",
    )
    assert ing["rows"] == 2
    assert ing["unique_reviews"] == 2
    done = fstore.find_done_reviews_for_recipe(
        store_root,
        "ds-test",
        ing["recipe_id"],
        ["work_genre", "work_has_twist", "work_pacing"],
    )
    assert done == {"r1", "r2"}


def _write_answers_gz(path: Path, probs: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps({"meta": {"reviews": 1}}) + "\n")
        fh.write(
            json.dumps(
                {
                    "review_id": "r1",
                    "start": 0,
                    "end": 10,
                    "input_tokens": 5,
                    "answers": {"f1": probs},
                }
            )
            + "\n"
        )


def test_compare_smoke_checks_tolerance_and_keys(tmp_path: Path):
    ref = tmp_path / "ref.jsonl.gz"
    ok = tmp_path / "ok.jsonl.gz"
    bad = tmp_path / "bad.jsonl.gz"
    _write_answers_gz(ref, {"a": 0.6, "b": 0.4})
    _write_answers_gz(ok, {"a": 0.61, "b": 0.39})
    _write_answers_gz(bad, {"a": 0.7, "b": 0.3})

    assert worker.compare_smoke(ref, ok) == pytest.approx(0.01)
    with pytest.raises(ValueError, match="Smoke diff"):
        worker.compare_smoke(ref, bad)

    miss = tmp_path / "miss.jsonl.gz"
    _write_answers_gz(miss, {"a": 1.0})
    with pytest.raises(ValueError, match="option mismatch"):
        worker.compare_smoke(ref, miss)


def test_claim_release_and_stale_reclaim(tmp_path: Path):
    claims = tmp_path / "claims"
    claims.mkdir()
    assert worker.claim(claims, "00000-n", "w1", stale_sec=60)
    assert not worker.claim(claims, "00000-n", "w2", stale_sec=60)
    # Same owner can re-acquire.
    assert worker.claim(claims, "00000-n", "w1", stale_sec=60)
    # Force stale mtime and verify w2 reclaims atomically.
    old_ts = time.time() - 120
    owner_file = claims / "00000-n" / "owner"
    os.utime(owner_file, (old_ts, old_ts))
    assert worker.claim(claims, "00000-n", "w2", stale_sec=60)
    assert owner_file.read_text(encoding="utf-8") == "w2"
    # w1 cannot release w2's claim.
    worker.release(claims, "00000-n", "w1")
    assert (claims / "00000-n").exists()
    worker.release(claims, "00000-n", "w2")
    assert not (claims / "00000-n").exists()


def test_stop_reason(tmp_path: Path):
    assert worker.stop_reason(tmp_path, min_free_bytes=1) is None
    assert "disk guard" in (worker.stop_reason(tmp_path, min_free_bytes=10**18) or "")
    (tmp_path / "STOP").write_text("", encoding="utf-8")
    assert worker.stop_reason(tmp_path, min_free_bytes=1) == "STOP file"


def test_work_loop_skips_done_and_records_single_failure(tmp_path: Path):
    run_dir = tmp_path / "run"
    local_dir = tmp_path / "local"
    shards_dir = tmp_path / "shards" / "reviews"
    shards_dir.mkdir(parents=True)
    s0 = shards_dir / "00000-n.jsonl"
    s1 = shards_dir / "00001-n.jsonl"
    s2 = shards_dir / "00002-n.jsonl"
    s3 = shards_dir / "00003-n.jsonl"
    for s in (s0, s1, s2, s3):
        s.write_text('{"review_id":"1","text":"hi"}\n', encoding="utf-8")

    # Pre-populate s0 as done and s1 as permanently failed (3 records).
    (run_dir / "out" / "00000-n").mkdir(parents=True)
    (run_dir / "out" / "00000-n" / "answers.jsonl.gz").write_bytes(b"done")
    (run_dir / "failed").mkdir(parents=True)
    for i in range(3):
        (run_dir / "failed" / f"00001-n.old-{i}").write_text("err", encoding="utf-8")

    called: list[str] = []

    def fake_runner(shard_path: Path, db_path: Path, target_dir: Path, **kwargs):
        called.append(shard_path.stem)
        if shard_path.stem == "00002-n":
            raise RuntimeError("transient boom")
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "answers.jsonl.gz").write_bytes(b"ok")
        return 0.1

    summary = worker.work_loop(
        [s0, s1, s2, s3],
        run_dir=run_dir,
        local_dir=local_dir,
        dataset="ds-test",
        model_id="m",
        port=18622,
        words=1500,
        concurrency=1,
        worker_id="w1",
        min_free_bytes=1,
        max_failures=3,
        shard_runner=fake_runner,
    )
    assert summary["done"] == 1
    assert summary["failed"] == 1
    assert "00000-n" not in called
    assert "00001-n" not in called
    assert "00002-n" in called
    assert "00003-n" in called
    assert (run_dir / "out" / "00003-n" / "answers.jsonl.gz").is_file()
    assert len(list((run_dir / "failed").glob("00002-n.w1.*"))) == 1
