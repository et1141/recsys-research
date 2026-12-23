"""Checks of the iteration-02 sampling artifacts and the clustering threshold rule."""

import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ITER01 = HERE.parent / "01-method-c-plus" / "artifacts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _meta():
    return json.loads((ART / "pools_metadata.json").read_text())


def _rows(meta):
    rows = {"c0": list(meta["c0"].values())}
    rows["c1"] = [p[k] for p in meta["c1"].values() for k in ("low", "high")]
    rows["c2"] = [r for d in meta["c2"].values() for r in d["reviews"]]
    rows["c3"] = [p[k] for p in meta["c3"].values() for k in ("low", "high")]
    return rows


def test_sampling_disjoint_and_stratified():
    meta = _meta()
    rows = _rows(meta)
    idxs = [r["raw_idx"] for stream in rows.values() for r in stream]
    assert len(idxs) == len(set(idxs))
    assert not set(idxs) & set(meta["iter01_used_raw_idx"])
    truth = json.loads((ITER01 / "audit_ground_truth.json").read_text())
    assert not set(idxs) & {v["raw_idx"] for pool in truth.values() for v in pool.values()}
    users = [{r["user"] for r in rows[s]} for s in ("c0", "c1", "c2")]
    assert not (users[0] & users[1] or users[0] & users[2] or users[1] & users[2])
    assert all(r["timestamp"] < meta["cutoff_exclusive"] for stream in rows.values() for r in stream)
    assert (len(rows["c0"]), len(meta["c1"]), len(meta["c2"])) == (600, 240, 120)
    assert set(Counter(r["rating"] for r in rows["c0"]).values()) == {120}
    for p in meta["c3"].values():
        assert p["high"]["rating"] - p["low"]["rating"] >= 3
        assert p["n_shared_items"] >= 5 and p["jaccard"] >= 0.15 and p["agree_frac_other"] >= 0.6
    for key in ("user", "item"):
        values = [r[key] for r in rows["c3"]] if key == "user" else [p["item"] for p in meta["c3"].values()]
        assert max(Counter(values).values()) <= 2


def test_batch_format():
    meta = _meta()
    files = sorted((ART / "batches").glob("*.json"))
    assert [f.name for f in files] == sorted(b["file"] for b in meta["batches"])
    assert len(files) == 32
    seen = {s: [] for s in ("c0", "c1", "c2", "c3")}
    keys = {"c0": ("reviews", "review_id"), "c1": ("pairs", "pair_id"),
            "c2": ("dossiers", "dossier_id"), "c3": ("pairs", "twin_pair_id")}
    for path in files:
        assert path.stat().st_size <= 40_000
        stream = path.name[:2]
        data = json.loads(path.read_text(encoding="utf-8"))
        ref = json.loads(next((ITER01 / "batches").glob(f"{stream}_*.json")).read_text(encoding="utf-8"))
        key, id_key = keys[stream]
        assert data.keys() == ref.keys() and data["stream"] == ref["stream"]
        assert data[key][0].keys() == ref[key][0].keys()
        if stream == "c2":
            assert data[key][0]["reviews"][0].keys() == ref[key][0]["reviews"][0].keys()
        seen[stream] += [u[id_key] for u in data[key]]
    for stream, ids in seen.items():
        assert sorted(ids) == sorted(meta[stream])
        assert all(i.startswith(f"i2_{stream}_") for i in ids)


def test_threshold_rule():
    cm = _load("cluster_mentions")

    def rec(t, largest, ge3):
        return {"threshold": t, "largest_share": largest, "share_in_ge3": ge3}

    # 0.44 has the best coverage but too large a cluster; 0.32 and 0.36 tie, so the lower one wins.
    scan = [rec(0.28, 0.02, 0.3), rec(0.32, 0.04, 0.6), rec(0.36, 0.05, 0.6), rec(0.44, 0.2, 0.9)]
    assert cm.choose_threshold(scan) == 0.32

    # 40 tight groups of 3 on orthogonal axes: each group is 2.5% of mentions.
    rng = np.random.default_rng(0)
    emb = np.repeat(np.eye(40), 3, axis=0) + rng.normal(scale=0.01, size=(120, 40))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    records, _ = cm.scan_thresholds(emb)
    assert cm.choose_threshold(records) == 0.24
    assert records[0]["n_clusters"] == 40 and records[0]["share_in_ge3"] == 1.0


def test_check_synthesis(tmp_path):
    cs = _load("check_synthesis")

    def write(name, data):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(data if isinstance(data, str) else json.dumps(data))

    def mention(i, cluster, **extra):
        base = {"id": f"m{i}", "iter": "i1", "stream": "c0", "source_id": f"r{i}", "kind": "horizontal_taste",
                "evidence_level": "evaluative_reaction", "flags": {}, "cluster_id": cluster}
        return json.dumps(base | extra)

    split = {"splits_similar_viewers_by_taste": True}
    write("mentions.jsonl", "\n".join([
        mention(0, "k000"), mention(1, "k000", iter="i2", stream="c3", flags=split),
        mention(2, "k001", source_id="r0", kind="vertical_quality"), mention(3, "k002"),
    ]))
    write("clusters.json", {"clusters": [{"cluster_id": c} for c in ("k000", "k001", "k002")]})
    write("subclusters.json", {"clusters": [{"cluster_id": "k000a", "parent_id": "k000", "mention_ids": ["m0", "m1"]}]})
    write("label_batches/label_01.json", {"clusters": [{"cluster_id": c} for c in ("k000", "k001", "k002", "k000a")]})
    labels = {"k000": "mixed", "k001": "mixed", "k002": "quality", "k000a": "taste_axis"}
    write("labels/label_01.json", {"labels": [{"cluster_id": c, "label": v} for c, v in labels.items()]})
    write("registry.csv", "canonical_id,status\npace,in_production\nold,backlog_unaudited\n")
    good = {"candidates": [{"canonical_id": "old", "source_clusters": ["k000a", "k001"]}], "rejected": []}
    write("synthesis.json", good)

    errors, rows = cs.check(tmp_path, tmp_path / "registry.csv")
    assert errors == []  # k000 is covered by its subcluster
    row = rows[0]
    assert (row["n_mentions"], row["n_source_units"], row["streams"]) == (3, 2, "c0;c3")
    assert (row["n_mentions_iter01"], row["n_mentions_iter02"]) == (2, 1)
    assert (row["user_taste_share"], row["c3_twin_split"], row["mixed_source"]) == (0.667, 1, "true")

    axis = {"canonical_id": "pace", "source_clusters": ["k009"]}
    write("synthesis.json", {"candidates": [axis, axis], "rejected": []})
    write("labels/label_01.json", {"labels": [{"cluster_id": "k001", "label": "mixed"}] * 2})
    errors, _ = cs.check(tmp_path, tmp_path / "registry.csv")
    text = "\n".join(errors)
    for expected in ("k000: 0 labels", "k001: 2 labels", "unknown source cluster k009", "used 2 times",
                     "collides", "k001: labelled mixed but neither used nor rejected"):
        assert expected in text
