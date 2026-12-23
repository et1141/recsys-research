"""Verification tests for EXP-032 leakage, blinding, ICC parity, and JEV pilot packs.

Run from repository root:
  KMP_USE_SHM=0 OMP_NUM_THREADS=1 PYTHONPATH=.venv/lib/python3.12/site-packages:src \
    /opt/homebrew/bin/python3.12 -m pytest -q \
    research/experiments/032-movies-user-aspect-discovery/iterations/01-method-c-plus/test_exp032.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from recsysup.extraction.schema import load_features

EXP_DIR = Path(__file__).resolve().parent
ART_DIR = EXP_DIR / "artifacts"
BATCH_DIR = ART_DIR / "batches"
SMOKE_MANIFEST = Path("data/local/exp025/smoke/manifest.tsv")
CUTOFF = 1325376000


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_disjointness_cutoff_and_smoke_exclusion() -> None:
    meta = json.loads((ART_DIR / "pools_metadata.json").read_text(encoding="utf-8"))
    gt = json.loads((ART_DIR / "audit_ground_truth.json").read_text(encoding="utf-8"))

    # Cutoff strictly pre-2012
    assert meta["cutoff_exclusive"] == CUTOFF
    for pool in ("natural", "panel"):
        for rec in gt[pool].values():
            assert int(rec["timestamp"]) < CUTOFF

    # Zero smoke overlap
    smoke_keys = set()
    with SMOKE_MANIFEST.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["domain"] == "movies":
                smoke_keys.add((row["user"], row["item"], int(row["timestamp"])))
    for pool in ("natural", "panel"):
        for rec in gt[pool].values():
            assert (rec["user"], rec["item"], int(rec["timestamp"])) not in smoke_keys

    # Zero D vs H user and item overlap
    d_users = set(meta["discovery"]["d_all_used_users"])
    d_items = set(meta["discovery"]["d_all_used_items"])
    hn_users = set(meta["audit"]["natural_users"])
    hp_users = set(meta["audit"]["panel_users"])
    hn_items = set(meta["audit"]["natural_items"])
    hp_items = set(meta["audit"]["panel_items"])

    assert len(d_users & (hn_users | hp_users)) == 0
    assert len(d_items & (hn_items | hp_items)) == 0
    assert len(hn_users & hp_users) == 0


def test_blind_audit_batches_and_rubric_zero_leaks() -> None:
    # Rubric blinding check
    rubric = json.loads((ART_DIR / "audit_rubric_blind.json").read_text(encoding="utf-8"))
    assert len(rubric["dimensions"]) == 18
    allowed_keys = {"audit_dim_id", "name", "work_question", "low", "mid", "high", "pref_rule"}
    leak_re = re.compile(r"\b(EXP-0?2[56]|anchor|cluster_\d+|c[0-3]_pair|is_prior)\b", re.IGNORECASE)
    for d in rubric["dimensions"]:
        assert set(d.keys()) == allowed_keys
        assert not leak_re.search(json.dumps(d))

    # Batch blinding check: only audit_id and text allowed inside reviews
    for pool, n_parts, expected_n in (("natural", 6, 160), ("panel", 8, 240)):
        seen_ids = set()
        for p in range(1, n_parts + 1):
            bpath = BATCH_DIR / f"audit_{pool}_{p}.json"
            assert bpath.stat().st_size <= 36_000
            data = json.loads(bpath.read_text(encoding="utf-8"))
            for r in data["reviews"]:
                assert set(r.keys()) == {"audit_id", "text"}
                assert not r["text"].startswith("Title:")
                seen_ids.add(r["audit_id"])
        assert len(seen_ids) == expected_n


def test_h_panel_structure_and_shuffling() -> None:
    gt_pan = json.loads((ART_DIR / "audit_ground_truth.json").read_text(encoding="utf-8"))["panel"]
    assert len(gt_pan) == 240
    uc = Counter(r["user"] for r in gt_pan.values())
    ic = Counter(r["item"] for r in gt_pan.values())
    assert len(uc) == 60
    assert all(c == 4 for c in uc.values())
    rows_ge4 = sum(1 for r in gt_pan.values() if ic[r["item"]] >= 4)
    assert rows_ge4 / 240.0 >= 0.85

    # Verify panel batches are shuffled across users (no single user has all 4 reviews in 1 batch)
    u_batches: dict[str, set[int]] = {}
    for p in range(1, 9):
        b = json.loads((BATCH_DIR / f"audit_panel_{p}.json").read_text(encoding="utf-8"))
        for r in b["reviews"]:
            u = gt_pan[r["audit_id"]]["user"]
            u_batches.setdefault(u, set()).add(p)
    assert sum(1 for bs in u_batches.values() if len(bs) >= 2) >= 55


def test_icc1_and_loo_residual_parity_with_exp025() -> None:
    eda = _load_module("eda025", Path("research/experiments/025-cross-domain-profiles/profile-eda/eda.py"))
    ev = _load_module("eval032", EXP_DIR / "evaluate_audit.py")

    rng = np.random.default_rng(42)
    y = rng.normal(size=120)
    g = rng.integers(0, 15, size=120)
    assert np.isclose(ev.icc1(y, g), eda.icc1(y, g), atol=1e-12)
    assert np.allclose(ev.leave_one_out_residual(y, g), eda.leave_one_out_residual(y, g), atol=1e-12, equal_nan=True)


def test_central_candidate_registry_in_sync() -> None:
    ticket_dir = EXP_DIR.parent.parent
    with (ticket_dir / "candidates.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [r["canonical_id"] for r in rows]
    assert len(ids) == len(set(ids))
    valid = {"in_production", "pilot_ready", "backlog_unaudited", "deferred", "rejected", "pilot_passed", "pilot_pruned"}
    assert {r["status"] for r in rows} <= valid
    by_id = {r["canonical_id"]: r for r in rows}

    # 11 EXP-025 production features
    prod = [r for r in rows if r["status"] == "in_production"]
    assert len(prod) == 11

    # Every feature packaged in this iteration has a row whose pack exists and contains its work_/preference_ pair.
    # Its status changes after a pilot (033, iteration 02).
    packaged = {f["id"] for f in json.loads((EXP_DIR / "features-movies-pilot-all" / "movies.json").read_text(encoding="utf-8"))["features"]}
    ready = [r for r in rows if r["pilot_pack"].startswith(f"iterations/{EXP_DIR.name}/")]
    assert {r["status"] for r in ready} <= {"pilot_ready", "pilot_passed", "pilot_pruned"}
    assert len(ready) == 10
    for r in ready:
        pack_dir = ticket_dir / r["pilot_pack"]
        assert (pack_dir / "movies.json").exists()
        pack_ids = {f["id"] for f in json.loads((pack_dir / "movies.json").read_text(encoding="utf-8"))["features"]}
        assert {f"work_{r['jev_slug']}", f"preference_{r['jev_slug']}"} <= pack_ids <= packaged

    # All 15 audited candidates are registered as audited in iteration 01
    with (EXP_DIR / "candidate_ranking.csv").open("r", encoding="utf-8") as f:
        for rr in csv.DictReader(f):
            row = by_id[rr["canonical_id"]]
            assert "01-method-c-plus" in row["seen_in_iterations"].split(";")
            assert row["last_audited_in"] == "01-method-c-plus"


def test_jev_pilot_packs_valid_and_8k_safe() -> None:
    state_ref = Path("research/experiments/025-cross-domain-profiles/features-core12/movies.state.txt").read_text(encoding="utf-8")
    manifest = json.loads((ART_DIR / "pilot_packs_manifest.json").read_text(encoding="utf-8"))
    by_name = {m["pack"]: m for m in manifest}

    for pack in ("features-movies-pilot-pack-a", "features-movies-pilot-pack-b"):
        pdir = EXP_DIR / pack
        feats = load_features(pdir / "movies.json")
        assert len(feats) == 10
        assert (pdir / "movies.state.txt").read_text(encoding="utf-8") == state_ref
        assert by_name[pack]["est_tokens_4500"] < 8192

    all_feats = load_features(EXP_DIR / "features-movies-pilot-all" / "movies.json")
    assert len(all_feats) == 20
    assert (EXP_DIR / "features-movies-pilot-all" / "movies.state.txt").read_text(encoding="utf-8") == state_ref
    ctl_gold = json.loads((ART_DIR / "controls-pilot" / "gold.json").read_text(encoding="utf-8"))
    assert len(ctl_gold) == 40
