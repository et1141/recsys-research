"""Sample the discovery pools of EXP-032 iteration 02 (pre-2012 Amazon Movies & TV 2014).

Run from the worktree root:
  KMP_USE_SHM=0 OMP_NUM_THREADS=1 PYTHONPATH=.venv/lib/python3.12/site-packages:src \
    /opt/homebrew/bin/python3.12 \
    research/experiments/032-movies-user-aspect-discovery/iterations/02-scaled-discovery/prepare_discovery.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
ITER01_DIR = HERE.parent / "01-method-c-plus"
ITER01 = ITER01_DIR / "artifacts"
OUT_DIR = HERE / "artifacts"
BATCH_DIR = OUT_DIR / "batches"
MANIFEST_033 = Path("data/local/exp033/manifest.tsv")

_spec = importlib.util.spec_from_file_location("iter01_prepare", ITER01_DIR / "prepare_discovery_and_audit.py")
it1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(it1)

SEED = 2026122302  # sampling order; the D/H split keeps the iteration-01 seed (it1.hash_unit)
MAX_BATCH_BYTES = 40_000
CHARS = {"c0": 560, "c1": 500, "c2": 380, "c3": 500}
N_C0_CELL, N_C1, N_C2, N_C3 = 60, 240, 120, 160
BATCHES = {"c0": 10, "c1": 8, "c2": 6, "c3": 8}
STREAM_NAMES = {
    "c0": ("c0_open", "C0_open_coding"),
    "c1": ("c1_same_film", "C1_same_film_contrast"),
    "c2": ("c2_same_user", "C2_same_user_dossier"),
    "c3": ("c3_cf_twins", "C3_cf_twins_divergent"),
}


class Row(NamedTuple):
    idx: int  # line number in the raw file
    user: str
    item: str
    rating: int
    ts: int
    words: int


def sort_key(label: str, value: str) -> bytes:
    return hashlib.sha256(f"{SEED}|{label}|{value}".encode()).digest()


def bucket_of(hist_len: int) -> str:
    return "1_5" if hist_len <= 5 else "6_plus"


def iter01_texts() -> set[tuple[int, str]]:
    """(char limit, shown text) of every iteration-01 discovery review."""
    out: set[tuple[int, str]] = set()
    for path in sorted((ITER01 / "batches").glob("c[0-3]_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        stream = path.name[:2]
        limit = {"c0": 560, "c1": 500, "c2": 380, "c3": 500}[stream]
        if stream == "c0":
            out |= {(limit, r["text"]) for r in data["reviews"]}
        elif stream == "c2":
            out |= {(limit, r["text"]) for d in data["dossiers"] for r in d["reviews"]}
        else:
            out |= {(limit, p[k]) for p in data["pairs"] for k in ("low_text", "high_text")}
    return out


def iter01_known_idx() -> set[int]:
    """Raw indices that iteration 01 stores directly (C0 ids and the audit ground truth)."""
    out: set[int] = set()
    for path in (ITER01 / "batches").glob("c0_*.json"):
        out |= {int(r["review_id"].split("_")[1]) for r in json.loads(path.read_text())["reviews"]}
    truth = json.loads((ITER01 / "audit_ground_truth.json").read_text())
    out |= {v["raw_idx"] for pool in truth.values() for v in pool.values()}
    return out


def load_rows() -> tuple[list[Row], set[int]]:
    """Same filters as iteration 01. Also returns the raw indices used in iteration 01.

    Iteration 01 did not store raw indices for C1-C3, so these are recovered by exact text match.
    """
    smoke = it1.load_smoke_keys()
    wanted = iter01_texts()
    limits = sorted({limit for limit, _ in wanted})
    found: set[tuple[int, str]] = set()
    used = iter01_known_idx()
    seen_copy: set[tuple] = set()
    seen_uit: set[tuple] = set()
    rows: list[Row] = []
    with gzip.open(it1.RAW_MOVIES, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            obj = json.loads(line)
            ts = int(obj["unixReviewTime"])
            body = (obj.get("reviewText") or "").strip()
            if ts >= it1.CUTOFF or not body:
                continue
            user, item, rating = str(obj["reviewerID"]), str(obj["asin"]), int(float(obj["overall"]))
            text = it1.format_discovery_text((obj.get("summary") or "").strip(), body)
            copy_key = (user, ts, len(text), rating)
            uit_key = (user, item, ts)
            if copy_key in seen_copy or uit_key in seen_uit or uit_key in smoke:
                continue
            seen_copy.add(copy_key)
            seen_uit.add(uit_key)
            rows.append(Row(idx, user, item, rating, ts, len(body.split())))
            for limit in limits:
                key = (limit, it1.clean_truncate(text, limit))
                if key in wanted:
                    found.add(key)
                    used.add(idx)
    assert found == wanted, f"{len(wanted - found)} iteration-01 texts not found in the raw file"
    return rows, used


def select_c0(elig: list[Row], hist: Counter) -> list[tuple[Row, str]]:
    cells = []
    used_u: set[str] = set()
    used_i: set[str] = set()
    for star in range(1, 6):
        for bucket in ("1_5", "6_plus"):
            cands = [r for r in elig if r.rating == star and 30 <= r.words <= 450 and bucket_of(hist[r.user]) == bucket]
            cands.sort(key=lambda r: sort_key(f"c0_{star}_{bucket}", f"{r.user}|{r.item}|{r.ts}"))
            picked = []
            for r in cands:
                if r.user in used_u or r.item in used_i:
                    continue
                used_u.add(r.user)
                used_i.add(r.item)
                picked.append((r, bucket))
                if len(picked) == N_C0_CELL:
                    break
            assert len(picked) == N_C0_CELL, f"C0 star={star} bucket={bucket}: {len(picked)}"
            cells.append(picked)
    return [x for cell in cells for x in cell]


def select_c1(d_by_item, elig_idx: set[int], used_u: set[str], used_i: set[str]):
    for min_std in (1.1, 1.0, 0.9, 0.8):
        cands = []
        for item, rs in d_by_item.items():
            if item in used_i or len(rs) < 4:
                continue
            std = float(np.std([r.rating for r in rs]))
            if std < min_std:
                continue
            ok = [r for r in rs if r.idx in elig_idx and 35 <= r.words <= 400 and r.user not in used_u]
            lows = [r for r in ok if r.rating <= 3]
            highs = [r for r in ok if r.rating >= 4]
            if lows and highs:
                cands.append((round(-std, 1), sort_key("c1_item", item), item, lows, highs))
        cands.sort(key=lambda x: x[:2])
        pairs = []
        pair_users: set[str] = set()
        for _, _, item, lows, highs in cands:
            if len(pairs) == N_C1:
                break
            lows.sort(key=lambda r: (r.rating not in (2, 3), sort_key("c1_l", f"{r.user}|{item}")))
            highs.sort(key=lambda r: (r.rating != 5, sort_key("c1_h", f"{r.user}|{item}")))
            chosen = next(
                (
                    (lo, hi)
                    for lo in lows
                    for hi in highs
                    if lo.user != hi.user and lo.user not in pair_users and hi.user not in pair_users
                ),
                None,
            )
            if chosen:
                pair_users |= {chosen[0].user, chosen[1].user}
                pairs.append({"item": item, "low": chosen[0], "high": chosen[1]})
        if len(pairs) == N_C1:
            return pairs, min_std
    raise AssertionError(f"C1: only {len(pairs)} pairs")


def select_c2(elig: list[Row], used_u: set[str]):
    by_user: dict[str, list[Row]] = defaultdict(list)
    for r in elig:
        if r.user not in used_u and 30 <= r.words <= 450:
            by_user[r.user].append(r)
    dossiers = []
    for user in sorted(by_user, key=lambda u: sort_key("c2_user", u)):
        picked: list[Row] = []
        items: set[str] = set()
        for label, keep in (("c2_l", lambda r: r.rating <= 3), ("c2_h", lambda r: r.rating >= 4)):
            pool = sorted(filter(keep, by_user[user]), key=lambda r: sort_key(label, f"{user}|{r.item}"))
            n = 0
            for r in pool:
                if n < 2 and r.item not in items:
                    picked.append(r)
                    items.add(r.item)
                    n += 1
        if len(picked) == 4:
            dossiers.append({"user": user, "reviews": sorted(picked, key=lambda r: r.ts)})
            if len(dossiers) == N_C2:
                return dossiers
    raise AssertionError(f"C2: only {len(dossiers)} dossiers")


def select_c3(d_by_user, excluded_users: set[str], free_idx: set[int]):
    """CF twins: >=5 shared films, Jaccard >=0.15, >=3 stars on the target, >=60% agreement elsewhere.

    All D users with 8-80 reviews are compared, with exact overlap counts.
    """
    pool = sorted(
        (u for u, rs in d_by_user.items() if 8 <= len(rs) <= 80 and u not in excluded_users),
        key=lambda u: sort_key("c3_pool", u),
    )
    history = [{r.item: r for r in d_by_user[u]} for u in pool]
    item_id: dict[str, int] = {}
    ui, ii = [], []
    for k, h in enumerate(history):
        for item in h:
            ui.append(k)
            ii.append(item_id.setdefault(item, len(item_id)))
    m = sparse.csr_matrix((np.ones(len(ui), np.int32), (ui, ii)), shape=(len(pool), len(item_id)))
    sizes = np.diff(m.indptr)

    cands = []
    mt = m.T.tocsr()
    for start in range(0, len(pool), 1000):
        ov = (m[start : start + 1000] @ mt).tocoo()
        a, b, n = ov.row + start, ov.col, ov.data
        keep = (b > a) & (n >= 5)
        a, b, n = a[keep], b[keep], n[keep]
        jacc = n / (sizes[a] + sizes[b] - n)
        for k1, k2, j in zip(a[jacc >= 0.15], b[jacc >= 0.15], jacc[jacc >= 0.15], strict=True):
            m1, m2 = history[k1], history[k2]
            shared = sorted(set(m1) & set(m2))
            options = []
            for item in shared:
                r1, r2 = m1[item], m2[item]
                diff = abs(r1.rating - r2.rating)
                if diff < 3 or len(shared) < 5:
                    continue
                if not all(r.idx in free_idx and 30 <= r.words <= 450 for r in (r1, r2)):
                    continue
                agreed = sum(abs(m1[x].rating - m2[x].rating) <= 1 for x in shared if x != item)
                frac = agreed / (len(shared) - 1)
                if frac < 0.60:
                    continue
                low, high = sorted((r1, r2), key=lambda r: r.rating)
                options.append(
                    {
                        "order": (-diff, -round(frac, 2), sort_key("c3_t", f"{pool[k1]}|{pool[k2]}|{item}")),
                        "item": item,
                        "n_shared_items": len(shared),
                        "jaccard": round(float(j), 4),
                        "n_agreed_other": int(agreed),
                        "agree_frac_other": round(float(frac), 4),
                        "low": low,
                        "high": high,
                    }
                )
            if options:
                cands.append(sorted(options, key=lambda o: o["order"]))
    cands.sort(key=lambda opts: opts[0]["order"])

    selected = []
    n_user: Counter = Counter()
    n_item: Counter = Counter()
    used: set[int] = set()
    for options in cands:
        if len(selected) == N_C3:
            break
        for o in options:
            low, high = o["low"], o["high"]
            if n_user[low.user] >= 2 or n_user[high.user] >= 2 or n_item[o["item"]] >= 2:
                continue
            if low.idx in used or high.idx in used:
                continue
            n_user.update([low.user, high.user])
            n_item[o["item"]] += 1
            used |= {low.idx, high.idx}
            selected.append(o)
            break
    return selected, len(cands), len(pool)


def split_c0(c0: list) -> list[list]:
    """c0 is ordered by cell; each batch gets the same number of reviews from each star x bucket cell."""
    per = N_C0_CELL // BATCHES["c0"]
    return [
        [x for cell in range(10) for x in c0[cell * N_C0_CELL + b * per : cell * N_C0_CELL + (b + 1) * per]]
        for b in range(BATCHES["c0"])
    ]


def batch_entries(stream: str, units: list, texts: dict[int, str], chars: int) -> tuple[str, list]:
    def t(r: Row) -> str:
        return it1.clean_truncate(texts[r.idx], chars)

    def pair(p: dict) -> dict:
        return {"low_rating": p["low"].rating, "low_text": t(p["low"]), "high_rating": p["high"].rating, "high_text": t(p["high"])}

    if stream == "c0":
        return "reviews", [
            {"review_id": uid, "rating": r.rating, "user_hist_bucket": b, "text": t(r)} for uid, (r, b) in units
        ]
    if stream == "c1":
        return "pairs", [{"pair_id": uid, **pair(p)} for uid, p in units]
    if stream == "c2":
        return "dossiers", [
            {
                "dossier_id": uid,
                "reviews": [{"film_idx": k + 1, "rating": r.rating, "text": t(r)} for k, r in enumerate(d["reviews"])],
            }
            for uid, d in units
        ]
    return "pairs", [
        {"twin_pair_id": uid, **{k: p[k] for k in ("n_shared_items", "jaccard", "n_agreed_other")}, **pair(p)}
        for uid, p in units
    ]


def write_stream(stream: str, batches: list[list], texts: dict[int, str]) -> list[dict]:
    """Write all batches of a stream with one truncation length that fits the byte limit."""
    prefix, label = STREAM_NAMES[stream]
    chars = CHARS[stream]
    while True:
        contents = []
        for part, units in enumerate(batches, start=1):
            key, entries = batch_entries(stream, units, texts, chars)
            payload = {"stream": label, "part": part, key: entries}
            contents.append(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        if max(len(c.encode("utf-8")) for c in contents) <= MAX_BATCH_BYTES:
            break
        chars -= 10
    if chars != CHARS[stream]:
        print(f"  RELAXED: {stream} truncation {CHARS[stream]} -> {chars} chars")
    out = []
    for part, content in enumerate(contents, start=1):
        path = BATCH_DIR / f"{prefix}_{part:02d}.json"
        path.write_text(content, encoding="utf-8")
        out.append({"file": path.name, "bytes": path.stat().st_size, "n": len(batches[part - 1]), "chars": chars})
    return out


def meta_row(r: Row) -> dict:
    return {"raw_idx": r.idx, "user": r.user, "item": r.item, "rating": r.rating, "timestamp": r.ts}


def main() -> None:
    rows, used01 = load_rows()
    hist = Counter(r.user for r in rows)  # before any exclusion, as in iteration 01
    with MANIFEST_033.open(encoding="utf-8") as f:
        users033 = {row["user"] for row in csv.DictReader(f, delimiter="\t")}

    side = {u: it1.hash_unit("u", u) < 0.75 for u in hist}
    item_side = {i: it1.hash_unit("i", i) < 0.75 for i in {r.item for r in rows}}
    d_rows = [r for r in rows if side[r.user] and item_side[r.item]]
    iter01_meta = json.loads((ITER01 / "pools_metadata.json").read_text())
    assert len(d_rows) == iter01_meta["partitions"]["D"]["rows"], "D partition differs from iteration 01"
    elig = [r for r in d_rows if r.idx not in used01 and r.user not in users033]
    print(f"kept={len(rows)} D={len(d_rows)} eligible={len(elig)} iter01_used={len(used01)} users033={len(users033)}")

    d_by_item: dict[str, list[Row]] = defaultdict(list)
    d_by_user: dict[str, list[Row]] = defaultdict(list)
    for r in d_rows:
        d_by_item[r.item].append(r)
        d_by_user[r.user].append(r)
    elig_idx = {r.idx for r in elig}

    c0 = select_c0(elig, hist)
    users0 = {r.user for r, _ in c0}
    c1, min_std = select_c1(d_by_item, elig_idx, users0, {r.item for r, _ in c0})
    users1 = {p[k].user for p in c1 for k in ("low", "high")}
    c2 = select_c2(elig, users0 | users1)
    idx012 = {r.idx for r, _ in c0} | {p[k].idx for p in c1 for k in ("low", "high")}
    idx012 |= {r.idx for d in c2 for r in d["reviews"]}
    c3, n_c3_cands, n_c3_pool = select_c3(d_by_user, users033, elig_idx - idx012)
    print(f"C0={len(c0)} C1={len(c1)} (min rating std {min_std}) C2={len(c2)} "
          f"C3={len(c3)} (candidate user pairs {n_c3_cands}, user pool {n_c3_pool})")

    # ids
    c0_units = [(f"i2_c0_{r.idx}", (r, b)) for r, b in c0]
    c1_units = [(f"i2_c1_{k:03d}", p) for k, p in enumerate(c1, 1)]
    c2_units = [(f"i2_c2_{k:03d}", d) for k, d in enumerate(c2, 1)]
    c3_units = [(f"i2_c3_{k:03d}", p) for k, p in enumerate(c3, 1)]

    # --- disjointness, cutoff and exclusion checks ---
    c3_rows = [p[k] for p in c3 for k in ("low", "high")]
    all_rows = [r for r, _ in c0] + [p[k] for p in c1 for k in ("low", "high")]
    all_rows += [r for d in c2 for r in d["reviews"]] + c3_rows
    idxs = [r.idx for r in all_rows]
    users2 = {d["user"] for d in c2}
    assert len(idxs) == len(set(idxs)), "review used twice"
    assert not (users0 & users1) and not (users0 & users2) and not (users1 & users2)
    assert all(r.ts < it1.CUTOFF for r in all_rows)
    assert not {r.user for r in all_rows} & users033
    assert not set(idxs) & used01
    assert all(side[r.user] and item_side[r.item] for r in all_rows)

    wanted = set(idxs)
    texts: dict[int, str] = {}
    with gzip.open(it1.RAW_MOVIES, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx in wanted:
                obj = json.loads(line)
                texts[idx] = it1.format_discovery_text(obj.get("summary") or "", obj.get("reviewText") or "")
    assert len(texts) == len(wanted)

    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "outputs").mkdir(exist_ok=True)
    for old in BATCH_DIR.glob("*.json"):
        old.unlink()
    manifest = write_stream("c0", split_c0(c0_units), texts)
    for stream, units in (("c1", c1_units), ("c2", c2_units), ("c3", c3_units)):
        n = BATCHES[stream]
        cuts = [round(k * len(units) / n) for k in range(n + 1)]
        manifest += write_stream(stream, [units[cuts[k] : cuts[k + 1]] for k in range(n)], texts)

    meta = {
        "seed": SEED,
        "split_seed": it1.SEED,
        "cutoff_exclusive": it1.CUTOFF,
        "raw_source": str(it1.RAW_MOVIES),
        "parameters": {
            "c0_per_star_bucket": N_C0_CELL,
            "c1_min_rating_std": min_std,
            "c3_user_pool": n_c3_pool,
            "c3_candidate_user_pairs": n_c3_cands,
            "max_batch_bytes": MAX_BATCH_BYTES,
        },
        "counts": {
            "D_rows": len(d_rows),
            "eligible_rows": len(elig),
            "c0_reviews": len(c0),
            "c1_pairs": len(c1),
            "c2_dossiers": len(c2),
            "c3_pairs": len(c3),
            "reviews_total": len(idxs),
        },
        "batches": manifest,
        "iter01_used_raw_idx": sorted(used01),
        "c0": {uid: meta_row(r) for uid, (r, _) in c0_units},
        "c1": {uid: {"item": p["item"], "low": meta_row(p["low"]), "high": meta_row(p["high"])} for uid, p in c1_units},
        "c2": {uid: {"user": d["user"], "reviews": [meta_row(r) for r in d["reviews"]]} for uid, d in c2_units},
        "c3": {
            uid: {
                **{k: p[k] for k in ("item", "n_shared_items", "jaccard", "n_agreed_other", "agree_frac_other")},
                "low": meta_row(p["low"]),
                "high": meta_row(p["high"]),
            }
            for uid, p in c3_units
        },
    }
    (OUT_DIR / "pools_metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    for b in manifest:
        print(f"  {b['file']}: {b['bytes']} bytes, {b['n']} units, {b['chars']} chars")


if __name__ == "__main__":
    main()
