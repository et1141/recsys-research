"""Build one feature row per EXP-025 manifest review (core12 + addon-v2 answers).

Output: data/local/exp025-coldstart/reviews.parquet (written atomically).

Per review: the option probabilities of each question are averaged over the
review's text windows. Every ordered question q gives
  q       = sum_o p(o) * pos(o), pos = linspace(-1, 1, n) over the non-unknown
            options in schema order (unknown contributes 0),
  known_q = 1 - p(unknown).
work_genre gives genre_<option> = p(option) for its 15 non-unknown options and
known_work_genre.

Usage: python features.py
"""

from __future__ import annotations

import gzip
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/adrianwalczak/Files/recsys-research")
DATA = ROOT / "data/local"
OUT = DATA / "exp025-coldstart"
MANIFESTS = [DATA / "exp025/manifest.tsv", DATA / "exp025-extra/manifest.tsv"]
ANSWERS = {"core12": DATA / "exp025-core12/out", "addon": DATA / "exp025-addon-v2/out"}
SCHEMAS = {
    "core12": ROOT / "research/experiments/025-cross-domain-profiles/features-core12",
    "addon": DATA / "exp025-addon-v2/features",
}
RECIPES = {
    ("core12", "books"): "7e088c575cdaddf31cae27956874fc7dc0c0e558efb82b12b1cfce4d0f5b706b",
    ("core12", "movies"): "6c302b1f1818d09c6b9cc0234fcd490aa599663c8012521c56c70f163a5bbc1b",
    ("addon", "books"): "510e8446d69b40811794f6ec7be713da348aa943749be87a4996463745c6ac3d",
    ("addon", "movies"): "4d3531aa76be",  # prefix; full ID must be shared by all shards
}
CUTOFF = 1325376000
N_REVIEWS = 1_141_021
GENRE = "work_genre"
UNKNOWN = "unknown"
TOL = 1e-4


def load_schema(pack: str) -> list[tuple[str, list[str]]]:
    """Return [(question, options in schema order)]; books and movies must agree."""
    orders = {}
    for domain in ("books", "movies"):
        spec = json.loads((SCHEMAS[pack] / f"{domain}.json").read_text())
        orders[domain] = [(f["id"], list(f["question"]["criteria"])) for f in spec["features"]]
    assert orders["books"] == orders["movies"], f"{pack}: books/movies option order differs"
    for q, opts in orders["books"]:
        assert opts.count(UNKNOWN) == 1, f"{pack}/{q}: needs exactly one unknown option"
        assert len(set(opts)) == len(opts), f"{pack}/{q}: duplicate options"
    return orders["books"]


SCHEMA = {pack: load_schema(pack) for pack in ANSWERS}


def output_columns() -> list[str]:
    cols = []
    for pack in ANSWERS:
        for q, opts in SCHEMA[pack]:
            if q == GENRE:
                cols += [f"genre_{o}" for o in opts if o != UNKNOWN] + ["known_work_genre"]
            else:
                cols += [q, f"known_{q}"]
    return cols


COLUMNS = output_columns()


def review_features(pack: str, probs: dict[str, dict[str, float]]) -> list[float]:
    """Map review-averaged option probabilities of one pack to feature values."""
    values = []
    for q, opts in SCHEMA[pack]:
        p = probs[q]
        known = [o for o in opts if o != UNKNOWN]
        if q == GENRE:
            values += [p[o] for o in known] + [1.0 - p[UNKNOWN]]
        else:
            pos = np.linspace(-1.0, 1.0, len(known))
            values += [float(sum(p[o] * x for o, x in zip(known, pos))), 1.0 - p[UNKNOWN]]
    return values


def read_pack(pack: str, shard: str) -> tuple[dict, dict]:
    """Return (meta, {review_id: (averaged probs, sorted windows, max end)})."""
    path = ANSWERS[pack] / shard / "answers.jsonl.gz"
    option_sets = {q: set(opts) for q, opts in SCHEMA[pack]}
    sums: dict[str, dict[str, dict[str, float]]] = {}
    windows: dict[str, list[tuple[int, int]]] = {}
    with gzip.open(path, "rt") as f:
        meta = json.loads(f.readline())["meta"]
        for line in f:
            rec = json.loads(line)
            rid = str(rec["review_id"])
            answers = rec["answers"]
            assert set(answers) == set(option_sets), f"{path}: question set differs"
            acc = sums.setdefault(rid, {q: dict.fromkeys(o, 0.0) for q, o in option_sets.items()})
            for q, p in answers.items():
                assert set(p) == option_sets[q], f"{path}/{rid}/{q}: option set differs"
                total = sum(p.values())
                assert abs(total - 1.0) <= TOL, f"{path}/{rid}/{q}: probabilities sum to {total}"
                for o, v in p.items():
                    acc[q][o] += v
            windows.setdefault(rid, []).append((int(rec["start"]), int(rec["end"])))
    out = {}
    for rid, acc in sums.items():
        n = len(windows[rid])
        probs = {q: {o: v / n for o, v in p.items()} for q, p in acc.items()}
        out[rid] = (probs, sorted(windows[rid]), max(e for _, e in windows[rid]))
    return meta, out


def process_shard(shard: str) -> dict:
    metas, packs = {}, {}
    for pack in ANSWERS:
        metas[pack], packs[pack] = read_pack(pack, shard)
    rids = sorted(packs["core12"])
    assert set(packs["addon"]) == set(rids), f"{shard}: packs cover different reviews"
    rows, chars, nwin, window_mismatch = [], [], [], 0
    for rid in rids:
        c_probs, c_win, c_end = packs["core12"][rid]
        a_probs, a_win, _ = packs["addon"][rid]
        window_mismatch += c_win != a_win
        rows.append(review_features("core12", c_probs) + review_features("addon", a_probs))
        chars.append(c_end)
        nwin.append(len(c_win))
    return {
        "shard": shard,
        "meta": {p: {k: metas[p].get(k) for k in ("stage", "recipe_id", "reviews")} for p in ANSWERS},
        "review_id": rids,
        "values": np.asarray(rows, dtype=np.float64).reshape(len(rids), len(COLUMNS)),
        "chars": np.asarray(chars, dtype=np.int64),
        "windows": np.asarray(nwin, dtype=np.int64),
        "window_mismatch": window_mismatch,
    }


def read_manifest() -> pd.DataFrame:
    dtype = {"review_id": str, "user": str, "item": str, "shard": str, "domain": str}
    m = pd.concat([pd.read_csv(p, sep="\t", dtype=dtype) for p in MANIFESTS], ignore_index=True)
    assert len(m) == N_REVIEWS, len(m)
    assert not m.duplicated(["shard", "review_id"]).any()
    assert (m["shard"].str.rsplit("-", n=1).str[1] == m["domain"]).all()
    return m


def main() -> None:
    manifest = read_manifest()
    shards = sorted(manifest["shard"].unique())
    print(f"manifest rows {len(manifest):,}, shards {len(shards):,}", flush=True)
    for pack, root in ANSWERS.items():
        missing = [s for s in shards if not (root / s / "answers.jsonl.gz").exists()]
        assert not missing, f"{pack}: {len(missing)} shards without answers, e.g. {missing[:3]}"

    with Pool(10) as pool:
        results = pool.map(process_shard, shards, chunksize=50)

    recipes: dict[tuple[str, str], set[str]] = {}
    for r in results:
        domain = r["shard"].rsplit("-", 1)[1]
        for pack, meta in r["meta"].items():
            assert meta["stage"] == "complete", f"{r['shard']}/{pack}: stage {meta['stage']}"
            assert meta["reviews"] == len(r["review_id"]), f"{r['shard']}/{pack}: review count"
            recipes.setdefault((pack, domain), set()).add(meta["recipe_id"])
    for key, ids in sorted(recipes.items()):
        assert len(ids) == 1, f"{key}: several recipe IDs {ids}"
        (rid,) = ids
        assert rid.startswith(RECIPES[key]), f"{key}: unexpected recipe {rid}"
        print(f"recipe {key}: {rid}")
    mismatch = sum(r["window_mismatch"] for r in results)
    print(f"reviews whose core12 and addon windows differ: {mismatch}")

    feats = pd.DataFrame(np.vstack([r["values"] for r in results]), columns=COLUMNS)
    feats.insert(0, "windows", np.concatenate([r["windows"] for r in results]))
    feats.insert(0, "chars", np.concatenate([r["chars"] for r in results]))
    feats.insert(0, "review_id", [rid for r in results for rid in r["review_id"]])
    feats.insert(0, "shard", [r["shard"] for r in results for _ in r["review_id"]])

    assert len(feats) == N_REVIEWS, f"answers cover {len(feats)} reviews"
    df = manifest.merge(feats, on=["shard", "review_id"], how="inner", validate="1:1")
    assert len(df) == N_REVIEWS, f"{len(df)} manifest rows with answers in both packs"
    assert not df.duplicated(["domain", "review_id"]).any(), "(domain, review_id) not unique"
    assert (df["timestamp"] < CUTOFF).all(), "review at or after the cutoff"
    assert np.isfinite(df[COLUMNS].to_numpy()).all()

    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "reviews.parquet.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, OUT / "reviews.parquet")
    print(f"wrote {OUT / 'reviews.parquet'}: {len(df):,} rows, {df.shape[1]} columns")
    print(df.groupby(["domain", "role", "split"]).size().to_string())


if __name__ == "__main__":
    main()
