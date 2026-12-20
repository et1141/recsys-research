"""EXP-025 cold-start ranking evaluation (protocol: README.md in this folder).

Usage:
  python run.py --split valid --positives all     # full grid -> selection-all.json
  python run.py --split valid --positives liked   # full grid -> selection-liked.json
  python run.py --split test|natural --positives all|liked   # frozen selection only

Inputs: data/local/exp025-coldstart/reviews.parquet (features.py), the raw Movies
ratings, and data/local/exp025/users.json. Outputs go to artifacts/.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import evalcore as E

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
ROOT = Path("/Users/adrianwalczak/Files/recsys-research")
DATA = ROOT / "data/local"
OUT = DATA / "exp025-coldstart"
RAW = ROOT / "data/raw/amazon-2014/reviews_Movies_and_TV_5.json.gz"
USERS = DATA / "exp025/users.json"
CUTOFF = 1325376000
N_CATALOGUE = 39_132
COHORT_SIZES = {"train": 13_235, "valid": 1_000, "test": 2_000, "natural": 3_585}
QUERY_COHORTS = ("valid", "test", "natural")

AXES = ["pace", "complexity", "intensity", "originality", "tonal_levity",
        "character_vs_plot", "sexual_sensuality", "character_warmth"]
PREF = [f"preference_{a}" for a in AXES]
WORK = [f"work_{'sensation_intensity' if a == 'intensity' else a}" for a in AXES]
GENRES = ["mystery_crime_thriller", "romance", "science_fiction_fantasy", "horror_supernatural",
          "drama_literary", "comedy", "action_adventure_war", "historical_fiction",
          "children_family", "biography_true_story", "religion_spirituality",
          "nonfiction_informational", "instructional_fitness_howto", "music_performance", "other"]
GENRE = [f"genre_{g}" for g in GENRES]
PROFILES = {"pref": PREF, "prefwork": PREF + WORK, "work": WORK, "genre": GENRE,
            "all": PREF + WORK + GENRE}

KS = [20, 100, 500, 2000]
BETAS = [0, 1]
NS = [100, 500, 2000]
NN_METHODS = ["cf_books", "nn_random"] + [f"nn_{p}" for p in PROFILES]
UI_METHODS = ["ui_pref", "ui_prefwork", "ui_item"]
BASELINES = ["pop", "cf_books", "nn_random"]
PAIRS = [("nn_prefwork", "nn_pref"), ("ui_prefwork_raw", "ui_pref_raw"),
         ("ui_prefwork_rerank", "ui_pref_rerank")]
BATCH = 500


def grid() -> list[dict]:
    configs = [{"name": "pop", "method": "pop"}]
    for m in NN_METHODS:
        for k in KS:
            for b in BETAS:
                configs.append({"name": f"{m}|k={k}|beta={b}", "method": m, "k": k, "beta": b})
    for m in UI_METHODS:
        configs.append({"name": f"{m}_raw", "method": f"{m}_raw", "base": m})
        for n in NS:
            configs.append({"name": f"{m}_rerank|N={n}", "method": f"{m}_rerank", "base": m, "N": n})
    return configs


# ---------------------------------------------------------------- loading


def load_ratings() -> pd.DataFrame:
    cache = OUT / "movies_ratings.parquet"
    if not cache.exists():
        rows = []
        with gzip.open(RAW, "rt") as f:
            for line in f:
                r = json.loads(line)
                rows.append((r["reviewerID"], r["asin"], float(r["overall"]), int(r["unixReviewTime"])))
        df = pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
        df.to_parquet(cache.with_suffix(".tmp"), index=False)
        os.replace(cache.with_suffix(".tmp"), cache)
    return pd.read_parquet(cache)


def load_inputs():
    users = {k: sorted(v) for k, v in json.loads(USERS.read_text()).items()}
    for k, n in COHORT_SIZES.items():
        assert len(users[k]) == len(set(users[k])) == n, (k, len(users[k]))
    sets = {k: set(v) for k, v in users.items()}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not sets[a] & sets[b], f"cohorts {a} and {b} overlap"
    cols = ["domain", "role", "split", "user", "item", "timestamp"] + PREF + WORK + GENRE
    rev = pd.read_parquet(OUT / "reviews.parquet", columns=cols)
    film_reviewers = set(rev.loc[rev["role"] == "item", "user"])
    for k, s in sets.items():
        assert not s & film_reviewers, f"{k} users among film reviewers"
    books = rev[(rev["domain"] == "books") & (rev["role"] == "user")]
    for k, s in sets.items():
        got = set(books.loc[books["split"] == k, "user"])
        assert got == s, f"books rows of split {k} do not match users.json"
    movies = rev[rev["domain"] == "movies"]
    assert set(movies["split"]) == {"film", "train"}
    assert set(movies.loc[movies["split"] == "train", "user"]) <= sets["train"]
    catalogue = sorted(movies.loc[(movies["role"] == "item") | (movies["split"] == "train"), "item"].unique())
    assert len(catalogue) == N_CATALOGUE, len(catalogue)
    return users, sets, books, movies, catalogue, load_ratings()


# ---------------------------------------------------------------- setup


def build(split: str, positives: str):
    users, sets, books, movies, catalogue, ratings = load_inputs()
    cat_set = set(catalogue)
    natural = split == "natural"
    queries = users[split]
    donors = users["train"]

    # Popularity, votes and targets (leak-free: query cohorts never feed votes/popularity).
    outside = set(ratings["user"]) - sets["valid"] - sets["test"] - sets["natural"]
    pop_pairs = E.positive_pairs(ratings, outside, cat_set, positives, ts_max=CUTOFF if natural else None)
    vote_pairs = E.positive_pairs(ratings, sets["train"], cat_set, positives,
                                  ts_max=CUTOFF if natural else None)
    target_pairs = E.positive_pairs(ratings, sets[split], cat_set, positives,
                                    ts_min=CUTOFF if natural else None)
    for q in QUERY_COHORTS:
        assert not set(pop_pairs["user"]) & sets[q] and not set(vote_pairs["user"]) & sets[q]
    films = E.popularity_order(pop_pairs["item"].value_counts(), catalogue)
    pop_count = pop_pairs["item"].value_counts().reindex(films, fill_value=0).to_numpy()

    Y_all = E.binary_matrix(vote_pairs, donors, films)
    n_pos_all = np.asarray(Y_all.sum(axis=1)).ravel()
    eligible = n_pos_all > 0  # n_v**beta needs n_v >= 1
    Y = Y_all[eligible]
    n_pos = n_pos_all[eligible]
    donor_ids = [d for d, e in zip(donors, eligible) if e]

    T = E.binary_matrix(target_pairs, queries, films).toarray() > 0
    has_target = T.any(axis=1)

    # Books profiles (user mean of review values); z-score stats from TRAIN donors only.
    prof = books.groupby("user")[PREF + WORK + GENRE].mean()
    n_books = books.groupby("user").size()
    donor_prof = prof.loc[donors]
    mu, sd = E.zscore_fit(donor_prof.to_numpy())
    zcols = list(prof.columns)
    zq = pd.DataFrame((prof.loc[queries].to_numpy() - mu) / sd, index=queries, columns=zcols)
    zd = pd.DataFrame((prof.loc[donor_ids].to_numpy() - mu) / sd, index=donor_ids, columns=zcols)

    # Books CF: binary user x book.
    book_ids = sorted(books["item"].unique())
    bq = E.binary_matrix(books.loc[books["user"].isin(sets[split]), ["user", "item"]], queries, book_ids)
    bd = E.binary_matrix(books.loc[books["user"].isin(set(donor_ids)), ["user", "item"]], donor_ids, book_ids)

    # Film profiles from extracted movie reviews (film reviewers + TRAIN users only).
    fm = movies[(movies["role"] == "item") | (movies["split"] == "train")]
    for q in QUERY_COHORTS:
        assert not set(fm["user"]) & sets[q], f"{q} review used in film profiles"
    film_prof = fm.groupby("item")[WORK + GENRE].mean().loc[films]
    fmu, fsd = E.zscore_fit(film_prof.to_numpy())
    zfilm = (film_prof.to_numpy() - fmu) / fsd  # columns WORK (8) then GENRE (15)

    ctx = dict(split=split, positives=positives, queries=queries, films=films, pop_count=pop_count,
               Y=Y, n_pos=n_pos, n_donors_eligible=len(donor_ids), T=T, has_target=has_target,
               zq=zq, zd=zd, prof_q=prof.loc[queries], bq=bq, bd=bd, zfilm=zfilm,
               n_books=n_books.loc[queries].to_numpy(),
               counts=dict(pop_pairs=len(pop_pairs), vote_pairs=len(vote_pairs),
                           target_pairs=len(target_pairs), donors=len(donors),
                           donors_with_votes=len(donor_ids), books=len(book_ids)))
    return ctx


# ---------------------------------------------------------------- ranking


def rank_all(ctx: dict, configs: list[dict]) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Top-10 film columns per config for every query user (batched)."""
    q = ctx["queries"]
    n_q, n_films = len(q), len(ctx["films"])
    nd = ctx["n_donors_eligible"]
    kmax = max([c["k"] for c in configs if "k" in c], default=0)
    lists = {c["name"]: np.empty((n_q, E.TOP), dtype=np.int64) for c in configs}
    fallback = {c["name"]: 0 for c in configs}

    # Random donors: drawn once for all users, independent of batching.
    rng = np.random.default_rng(0)
    rand_idx = np.stack([rng.permutation(nd)[: min(kmax, nd)] for _ in range(n_q)]) if kmax else None

    zwork_film = ctx["zfilm"][:, :8]
    zall_film = ctx["zfilm"]
    for s in range(0, n_q, BATCH):
        rows = slice(s, min(s + BATCH, n_q))
        n_b = rows.stop - rows.start
        tops: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        need = {c["method"] for c in configs}
        for m in NN_METHODS:
            if m not in need:
                continue
            if m == "nn_random":
                idx = rand_idx[rows]
                tops[m] = (np.ones(idx.shape), idx)
                continue
            if m == "cf_books":
                sim = E.binary_cosine(ctx["bq"][rows], ctx["bd"])
            else:
                cols = PROFILES[m[3:]]
                sim = E.cosine(ctx["zq"][cols].to_numpy()[rows], ctx["zd"][cols].to_numpy())
            idx = E.topk_rows(sim, kmax)
            tops[m] = (np.take_along_axis(sim, idx, axis=1), idx)
        content = {}
        if "ui_pref_raw" in need or "ui_pref_rerank" in need:
            content["ui_pref"] = ctx["prof_q"][PREF].to_numpy()[rows] @ zwork_film.T
        if "ui_prefwork_raw" in need or "ui_prefwork_rerank" in need:
            zq = ctx["zq"]
            u = zq[PREF].to_numpy()[rows] + zq[WORK].to_numpy()[rows]
            content["ui_prefwork"] = E.cosine(u, zwork_film)
        if "ui_item_raw" in need or "ui_item_rerank" in need:
            content["ui_item"] = E.cosine(ctx["zq"][WORK + GENRE].to_numpy()[rows], zall_film)

        for c in configs:
            m = c["method"]
            if m == "pop":
                scores = np.zeros((n_b, n_films))
            elif m in NN_METHODS:
                sim_top, idx = tops[m]
                W, none = E.neighbour_weights(sim_top, idx, ctx["n_pos"], c["k"], c["beta"], nd)
                scores = E.vote_scores(W, ctx["Y"])
                fallback[c["name"]] += int(none.sum())
            elif m.endswith("_raw"):
                scores = content[c["base"]]
            else:
                scores = E.rerank_scores(content[c["base"]], c["N"])
            lists[c["name"]][rows] = E.topk_rows(scores, E.TOP)
        print(f"  ranked users {rows.stop}/{n_q}", flush=True)
    return lists, fallback


# ---------------------------------------------------------------- evaluation


def per_user(ctx, lists, fallback, configs):
    """Per-user metrics of every config (users with >= 1 target) and the grid means."""
    ev = ctx["has_target"]
    per = {c["name"]: E.rank_metrics(lists[c["name"]][ev], ctx["T"][ev]) for c in configs}
    grid_table = {c["name"]: {**{k: v for k, v in c.items() if k != "name"},
                              **{m: float(v.mean()) for m, v in per[c["name"]].items()},
                              "fallback_users": fallback[c["name"]]} for c in configs}
    return per, grid_table


def method_stats(ctx, lists, per, grid_table, selected_names):
    """Bootstrap CIs, shuffled-user control and Books-history breakdown per selected method."""
    ev = ctx["has_target"]
    T = ctx["T"][ev]
    sel = {m: per[name] for m, name in selected_names.items()}
    bins = E.book_bin(ctx["n_books"][ev])
    labels = [f"{lo}-{hi}" if hi else f"{lo}+" for lo, hi in E.BOOK_BINS]
    methods = {}
    for m, name in selected_names.items():
        r = {"config": name, **grid_table[name]}
        r["vs"] = {b: E.paired_bootstrap(sel[m]["ndcg"], sel[b]["ndcg"])
                   for b in BASELINES if b != m and b in sel}
        if m != "pop":
            r["shuffle"] = E.shuffled_control(lists[name][ev], T)
        r["by_books"] = {lab: {"n": int((bins == lab).sum()),
                               "ndcg": float(sel[m]["ndcg"][bins == lab].mean())}
                         for lab in labels if (bins == lab).any()}
        methods[m] = r
    pairs = {f"{a} - {b}": E.paired_bootstrap(sel[a]["ndcg"], sel[b]["ndcg"])
             for a, b in PAIRS if a in sel and b in sel}
    return methods, pairs


def select(grid_table: dict) -> dict[str, str]:
    best: dict[str, str] = {}
    for name, r in grid_table.items():  # grid order breaks ties
        if r["method"] not in best or r["ndcg"] > grid_table[best[r["method"]]]["ndcg"]:
            best[r["method"]] = name
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["valid", "test", "natural"])
    ap.add_argument("--positives", required=True, choices=["all", "liked"])
    a = ap.parse_args()
    ART.mkdir(exist_ok=True)
    sel_path = ART / f"selection-{a.positives}.json"
    configs = grid()
    if a.split == "valid":
        selection = None
    else:
        if not sel_path.exists():
            raise SystemExit(f"{sel_path.name} missing: run --split valid --positives {a.positives} first")
        selection = json.loads(sel_path.read_text())["selected"]
        wanted = set(selection.values())
        configs = [c for c in configs if c["name"] in wanted]
        assert len(configs) == len(wanted)

    t0 = time.time()
    ctx = build(a.split, a.positives)
    print(f"setup {time.time() - t0:.0f}s: {ctx['counts']}", flush=True)
    lists, fallback = rank_all(ctx, configs)
    print(f"ranking {time.time() - t0:.0f}s", flush=True)
    per, grid_table = per_user(ctx, lists, fallback, configs)
    selected = selection if selection is not None else select(grid_table)
    methods, pairs = method_stats(ctx, lists, per, grid_table, selected)
    print(f"evaluation {time.time() - t0:.0f}s", flush=True)

    ev = ctx["has_target"]
    tag = f"{a.split}-{a.positives}"
    result = {
        "split": a.split, "positives": a.positives, "cohort": len(ctx["queries"]),
        "evaluated": int(ev.sum()), "no_target": int((~ev).sum()), "catalogue": len(ctx["films"]),
        "counts": ctx["counts"], "selected": selected, "methods": methods, "pairs": pairs,
        "grid": grid_table,
    }
    (ART / f"{tag}.json").write_text(json.dumps(result, indent=1))
    if a.split == "valid":
        sel_path.write_text(json.dumps({"tuned_on": f"{tag} NDCG@10", "selected": selected}, indent=1))

    users = np.asarray(ctx["queries"])[ev]
    frame = {"user": users, "n_books": ctx["n_books"][ev], "n_targets": ctx["T"][ev].sum(axis=1)}
    for m, name in selected.items():
        for metric, v in per[name].items():
            frame[f"{metric}:{m}"] = v
    pd.DataFrame(frame).to_parquet(ART / f"{tag}-peruser.parquet", index=False)
    if a.split == "valid":
        pd.DataFrame({"user": users, **{c["name"]: per[c["name"]]["ndcg"] for c in configs}}).to_parquet(
            ART / f"{tag}-grid-ndcg-peruser.parquet", index=False)
    films = np.asarray(ctx["films"])
    np.savez_compressed(ART / f"{tag}-lists.npz", user=np.asarray(ctx["queries"]).astype(str),
                        has_target=ev, **{m: films[lists[n]].astype(str) for m, n in selected.items()})
    print_table(result)
    print(f"done {time.time() - t0:.0f}s")


def print_table(r: dict) -> None:
    print(f"\n{r['split']} / positives={r['positives']}: cohort {r['cohort']}, evaluated "
          f"{r['evaluated']}, no target {r['no_target']}")
    print(f"{'method':20s} {'config':30s} {'NDCG':>7s} {'Rec':>7s} {'HR':>6s} "
          f"{'shuf':>7s} {'p':>6s}  CI vs pop / cf_books / nn_random")
    for m, x in r["methods"].items():
        sh = x.get("shuffle", {})
        ci = " ".join(f"{b}:{v['diff']:+.4f}[{v['lo']:+.4f},{v['hi']:+.4f}]" for b, v in x["vs"].items())
        print(f"{m:20s} {x['config']:30s} {x['ndcg']:7.4f} {x['recall']:7.4f} {x['hr']:6.3f} "
              f"{sh.get('shuffled', float('nan')):7.4f} {sh.get('p', float('nan')):6.3f}  {ci}")
    for k, v in r["pairs"].items():
        print(f"{k}: {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]")


if __name__ == "__main__":
    main()
