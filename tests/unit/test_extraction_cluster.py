"""Unit tests for src/recsysup/extraction/cluster.py."""

from __future__ import annotations

import gzip
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from recsysup import features as fstore
from recsysup.extraction import cluster


def _setup_store(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    store_root = tmp_path / "store"
    raw = tmp_path / "reviews.jsonl.gz"
    rows = [
        {
            "review_id": "0",
            "reviewerID": "u1",
            "asin": "i1",
            "overall": 5,
            "unixReviewTime": 1300000000,  # 2011
            "summary": "Great",
            "reviewText": "Short fun movie.",
        },
        {
            "review_id": "1",
            "reviewerID": "u2",
            "asin": "i2",
            "overall": 4,
            "unixReviewTime": 1300000100,  # 2011
            "summary": "Long",
            "reviewText": " ".join(["word"] * 800),
        },
        {
            "review_id": "2",
            "reviewerID": "u3",
            "asin": "i3",
            "overall": 3,
            "unixReviewTime": 1360000000,  # 2013
            "summary": "Later",
            "reviewText": "Should be skipped by before=2013.",
        },
        {
            "review_id": "3",
            "reviewerID": "u4",
            "asin": "i4",
            "overall": 2,
            "unixReviewTime": 1300000200,  # 2011
            "summary": "Blank",
            "reviewText": "   ",
        },
    ]
    with gzip.open(raw, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    fstore.init_dataset(root=store_root, dataset_id="ds-movies", raw_path=raw)

    features_json = tmp_path / "features.json"
    features_json.write_text(
        json.dumps(
            {
                "features": [
                    {
                        "id": "work_mood",
                        "version": 1,
                        "description": "Mood",
                        "question": {
                            "type": "choice",
                            "instructions": "Pick mood",
                            "criteria": {
                                "light": "Light",
                                "dark": "Dark",
                                "unknown": "Unknown",
                            },
                        },
                    },
                    {
                        "id": "work_other",
                        "version": 1,
                        "description": "Other",
                        "question": {
                            "type": "choice",
                            "instructions": "Pick other",
                            "criteria": {"yes": "Yes", "no": "No"},
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    state_file = tmp_path / "state.txt"
    state_file.write_text("Evaluate this review.", encoding="utf-8")
    return store_root, raw, features_json, state_file


def _write_fake_shard_out(
    out_dir: Path, shard_name: str, review_ids: list[str], char_counts: dict[str, int]
) -> None:
    target = out_dir / shard_name
    target.mkdir(parents=True, exist_ok=True)
    with gzip.open(target / "answers.jsonl.gz", "wt", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"meta": {"model_id": "clef-test", "reviews": len(review_ids)}})
            + "\n"
        )
        for rid in review_ids:
            fh.write(
                json.dumps(
                    {
                        "review_id": rid,
                        "start": 0,
                        "end": char_counts[rid],
                        "input_tokens": 10,
                        "answers": {
                            "work_mood": {"light": 0.7, "dark": 0.2, "unknown": 0.1}
                        },
                    }
                )
                + "\n"
            )


def test_parse_compute_defaults_and_warnings(capsys):
    assert cluster.parse_compute("all") == ["3060", "opus0", "opus2", "opus3"]
    assert cluster.parse_compute("3060,opus0,3060") == ["3060", "opus0"]
    assert cluster.parse_compute("opus1,opus2") == ["opus1", "opus2"]
    assert "opus1" in capsys.readouterr().err
    with pytest.raises(ValueError, match="Unknown compute target"):
        cluster.parse_compute("opus9")


def test_prepare_dry_run_and_script_syntax(tmp_path: Path):
    store_root, _, features_json, state_file = _setup_store(tmp_path)
    extract_root = tmp_path / "extractions"

    dry = cluster.prepare(
        run_id="run-mood-1",
        dataset="movies",
        features_path=features_json,
        state_file=state_file,
        recipe_name="mood1",
        select=["work_mood"],
        before=2013,
        extract_root=extract_root,
        store_root=store_root,
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert dry["missing_reviews"] == 2
    assert dry["total_shards"] == 2  # 1 normal + 1 long
    assert not (extract_root / "run-mood-1").exists()

    manifest = cluster.prepare(
        run_id="run-mood-1",
        dataset="movies",
        features_path=features_json,
        state_file=state_file,
        recipe_name="mood1",
        select=["work_mood"],
        before=2013,
        fleet_workers=2,
        extract_root=extract_root,
        store_root=store_root,
    )
    run_dir = Path(manifest["run_dir"])
    assert manifest["missing_reviews"] == 2
    assert manifest["total_shards"] == 2
    assert (run_dir / "code/src/recsysup/extraction/worker.py").is_file()
    assert (run_dir / "shards/smoke/smoke.jsonl").is_file()
    assert (run_dir / "scripts/pilot.json").is_file()
    fleet = json.loads((run_dir / "scripts/fleet.json").read_text(encoding="utf-8"))
    assert len(fleet) == 2
    assert "recsysup.extraction.worker" in fleet[0]["cmd"]
    if str(run_dir).startswith("/Ziob/"):
        assert "/ziob/" in fleet[0]["workdir"]

    for script in ("pilot.sbatch", "slurm-3090.sbatch", "slurm-3080.sbatch"):
        path = run_dir / "scripts" / script
        assert path.is_file()
        subprocess.run(["bash", "-n", str(path)], check=True)


def test_prepare_skips_already_ingested_and_detects_recipe_conflict(tmp_path: Path):
    store_root, _, features_json, state_file = _setup_store(tmp_path)
    extract_root = tmp_path / "extractions"
    m1 = cluster.prepare(
        run_id="run-mood-1",
        dataset="ds-movies",
        features_path=features_json,
        state_file=state_file,
        recipe_name="mood1",
        select=["work_mood"],
        before=2013,
        extract_root=extract_root,
        store_root=store_root,
    )
    run_dir = Path(m1["run_dir"])
    t0 = fstore.format_raw_review_text(
        {"summary": "Great", "reviewText": "Short fun movie."}
    )[0]
    t1 = fstore.format_raw_review_text(
        {"summary": "Long", "reviewText": " ".join(["word"] * 800)}
    )[0]
    _write_fake_shard_out(run_dir / "out", "00000-n", ["0"], {"0": len(t0)})
    _write_fake_shard_out(run_dir / "out", "00001-L", ["1"], {"1": len(t1)})

    ing = cluster.ingest(run_dir, store_root=store_root)
    assert ing["unique_reviews"] == 2

    # Second prepare with the same recipe finds 0 missing reviews.
    m2 = cluster.prepare(
        run_id="run-mood-2",
        dataset="ds-movies",
        features_path=features_json,
        state_file=state_file,
        recipe_name="mood1",
        select=["work_mood"],
        before=2013,
        extract_root=extract_root,
        store_root=store_root,
    )
    assert m2["missing_reviews"] == 0
    assert m2["total_shards"] == 0

    # Conflicting recipe_name fails fast.
    with pytest.raises(ValueError, match="already named"):
        cluster.prepare(
            run_id="run-mood-3",
            dataset="ds-movies",
            features_path=features_json,
            state_file=state_file,
            recipe_name="wrong-name",
            select=["work_mood"],
            before=2013,
            extract_root=extract_root,
            store_root=store_root,
        )


def test_prepare_reuses_shards_dir(tmp_path: Path):
    import os

    store_root, _, features_json, state_file = _setup_store(tmp_path)
    extract_root = tmp_path / "extractions"
    shared = tmp_path / "shared-shards" / "reviews"
    shared.mkdir(parents=True)
    (shared / "00000-n.jsonl").write_text(
        '{"review_id":"0","text":"hi"}\n', encoding="utf-8"
    )

    m = cluster.prepare(
        run_id="run-reuse",
        dataset="ds-movies",
        features_path=features_json,
        state_file=state_file,
        recipe_name="mood-reuse",
        select=["work_mood"],
        shards_dir=shared.parent,
        extract_root=extract_root,
        store_root=store_root,
    )
    run_dir = Path(m["run_dir"])
    shards_link = run_dir / "shards"
    assert shards_link.is_symlink()
    assert not Path(os.readlink(shards_link)).is_absolute()
    assert (shards_link / "reviews" / "00000-n.jsonl").is_file()
    assert m["shards_dir"] == str(run_dir.resolve() / "shards")
    assert m["total_shards"] == 1
    assert m["missing_reviews"] == 1


def test_launch_pilot_and_slurm_only(tmp_path: Path):
    store_root, _, features_json, state_file = _setup_store(tmp_path)
    extract_root = tmp_path / "extractions"
    m = cluster.prepare(
        run_id="run-slurm",
        dataset="ds-movies",
        features_path=features_json,
        state_file=state_file,
        recipe_name="mood-s",
        select=["work_mood"],
        compute="opus0,opus2",
        before=2013,
        extract_root=extract_root,
        store_root=store_root,
    )
    run_dir = Path(m["run_dir"])
    cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmds.append(list(cmd))
        if "pilot" in " ".join(cmd):
            ref = run_dir / "smoke" / "reference" / "answers.jsonl.gz"
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_bytes(b"ok")
        return subprocess.CompletedProcess(
            cmd, 0, stdout="Submitted batch job 123\n", stderr=""
        )

    with patch.object(cluster.subprocess, "run", side_effect=fake_run):
        res = cluster.launch(run_dir, poll_sec=0.01)
    assert res["launched"] is True
    assert res["submitted"] == ["opus0", "opus2"]
    assert any("pilot.sbatch" in " ".join(c) for c in cmds)
    assert any(
        "opus0" in " ".join(c) and "slurm-3090.sbatch" in " ".join(c) for c in cmds
    )
    assert any(
        "opus2" in " ".join(c) and "slurm-3080.sbatch" in " ".join(c) for c in cmds
    )


def test_watch_auto_clears_transient_and_completes_with_perm_failed(tmp_path: Path):
    store_root, _, features_json, state_file = _setup_store(tmp_path)
    extract_root = tmp_path / "extractions"
    m = cluster.prepare(
        run_id="run-watch",
        dataset="ds-movies",
        features_path=features_json,
        state_file=state_file,
        recipe_name="mood-w",
        select=["work_mood"],
        before=2013,
        extract_root=extract_root,
        store_root=store_root,
    )
    run_dir = Path(m["run_dir"])
    # 1 done + 1 permanently failed (3 records) == 2 total_shards.
    (run_dir / "out" / "00000-n").mkdir(parents=True)
    (run_dir / "out" / "00000-n" / "answers.jsonl.gz").write_bytes(b"ok")
    for i in range(3):
        (run_dir / "failed" / f"00001-L.w{i}.123").write_text("boom", encoding="utf-8")
    transient = run_dir / "failed" / "00000-n.lab007-14-999.123"
    transient.write_text("FileNotFoundError: NFS glitch", encoding="utf-8")

    rc = cluster.watch(run_dir, interval=1, max_restarts=1)
    assert rc == 0
    assert not transient.exists()
    assert (run_dir / "failed.old" / transient.name).is_file()


def test_watch_exhausts_restarts_and_stops_on_flag(tmp_path: Path):
    store_root, _, features_json, state_file = _setup_store(tmp_path)
    extract_root = tmp_path / "extractions"
    m = cluster.prepare(
        run_id="run-watch-2",
        dataset="ds-movies",
        features_path=features_json,
        state_file=state_file,
        recipe_name="mood-w2",
        select=["work_mood"],
        compute="opus0",
        before=2013,
        extract_root=extract_root,
        store_root=store_root,
    )
    run_dir = Path(m["run_dir"])
    ref = run_dir / "smoke" / "reference" / "answers.jsonl.gz"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_bytes(b"ok")

    def fake_fail(cmd, **kwargs):
        if cmd[0] == "squeue":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="slurm down")

    with (
        patch.object(cluster.subprocess, "run", side_effect=fake_fail),
        patch.object(cluster.time, "sleep", return_value=None),
    ):
        assert cluster.watch(run_dir, interval=1, max_restarts=1) == 1

    cluster.stop(run_dir)
    assert cluster.watch(run_dir, interval=1, max_restarts=1) == 0


def test_run_e2e_resumes_and_ingests(tmp_path: Path):
    store_root, _, features_json, state_file = _setup_store(tmp_path)
    extract_root = tmp_path / "extractions"
    t0 = fstore.format_raw_review_text(
        {"summary": "Great", "reviewText": "Short fun movie."}
    )[0]
    t1 = fstore.format_raw_review_text(
        {"summary": "Long", "reviewText": " ".join(["word"] * 800)}
    )[0]

    def fake_launch(run_dir: Path, **kwargs):
        _write_fake_shard_out(run_dir / "out", "00000-n", ["0"], {"0": len(t0)})
        _write_fake_shard_out(run_dir / "out", "00001-L", ["1"], {"1": len(t1)})
        return {"launched": True, "submitted": ["3060"]}

    with patch.object(cluster, "launch", side_effect=fake_launch):
        res = cluster.run_e2e(
            run_id="run-e2e",
            dataset="ds-movies",
            features_path=features_json,
            state_file=state_file,
            recipe_name="mood-e2e",
            select=["work_mood"],
            before=2013,
            extract_root=extract_root,
            store_root=store_root,
        )
    assert res["stage"] == "ingested"
    assert res["ingest"]["unique_reviews"] == 2
    assert "work_mood" in fstore.format_status(
        store_root, dataset="ds-movies", before=2013
    )


def test_watch_tops_up_partial_fleet(tmp_path: Path):
    store_root, _, features_json, state_file = _setup_store(tmp_path)
    extract_root = tmp_path / "extractions"
    m = cluster.prepare(
        run_id="run-topup",
        dataset="ds-movies",
        features_path=features_json,
        state_file=state_file,
        recipe_name="mood-topup",
        select=["work_mood"],
        compute="3060",
        fleet_workers=5,
        before=2013,
        extract_root=extract_root,
        store_root=store_root,
    )
    run_dir = Path(m["run_dir"])
    manifest = cluster.load_run_manifest(run_dir)
    manifest["total_shards"] = 10
    (run_dir / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ref = run_dir / "smoke" / "reference" / "answers.jsonl.gz"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_bytes(b"ok")

    submitted: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        submitted.append(list(cmd))
        if cmd[-1] == "ls":
            out = (
                "│ 1 │ running │ lab01 │ run-topup-w01 │ cmd │ ts │\n"
                "│ 2 │ running │ lab02 │ run-topup-w02 │ cmd │ ts │\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if "submit" in cmd:
            cluster.stop(run_dir)
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout="submitted job 3 name=run-topup-w01\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        patch.object(cluster.subprocess, "run", side_effect=fake_run),
        patch.object(cluster.time, "sleep", return_value=None),
    ):
        rc = cluster.watch(run_dir, interval=1, max_restarts=2)

    assert rc == 0
    topup_path = run_dir / "scripts" / "fleet-topup.json"
    assert topup_path.is_file()
    topup_jobs = json.loads(topup_path.read_text(encoding="utf-8"))
    assert len(topup_jobs) == 3
    assert any(str(topup_path) in " ".join(c) for c in submitted)
