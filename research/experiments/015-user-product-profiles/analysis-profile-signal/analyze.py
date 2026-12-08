"""Do the existing user profiles carry personalization signal on MemoryCD Electronics?

Temporal leave-last-5-out ranking test for 323 MemoryCD users. Each held-out
Electronics item is ranked against 99 sampled negatives. Profiles use only
reviews written before the user's held-out cutoff.

Usage (from the repository root; scikit-learn, scipy and matplotlib are not project dependencies):

    uv run --with scikit-learn --with scipy --with matplotlib python \
        research/experiments/015-user-product-profiles/analysis-profile-signal/analyze.py \
        --reviews  <exp015>/artifacts/clef-case-study-20261208/review-selection/sources/cross_domain_users_sampled.jsonl.gz \
        --products <exp015>/artifacts/electronics-flash-benefits12-v1-results/results-slim.jsonl \
        --meta     <exp015>/artifacts/memorycd-products-20261207/sources/Electronics.jsonl.gz \
        --case20-electronics <scratch>/elec.slim.jsonl.gz \
        --case20-books       <scratch>/books.slim.jsonl.gz \
        --embeddings         <scratch>/embeddings.npz

`*.slim.jsonl.gz` hold {case_id, p: {question: {option: prob}}} rows cut from the
case20 `cases.results.jsonl` files (see README). `embeddings.npz` comes from embed.py.
Writes results.csv, stats.json and figures beside this script.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).parent
F = ["monetary_economy", "time_saving", "ease_of_use", "effectiveness_reliability", "durability",
     "aesthetics", "sensory_pleasure", "entertainment", "novelty_discovery", "knowledge_growth",
     "environmental_responsibility", "prestige_image"]
SHORT = ["Monetary", "Time saving", "Ease of use", "Effectiveness", "Durability", "Aesthetics",
         "Sensory", "Entertainment", "Novelty", "Knowledge", "Environment", "Prestige"]
OPTS = ["none", "low", "moderate", "high", "unknown", "not_applicable"]
DOM = "Electronics"
# mixed18 score feature -> matching product-benefit dimension index.
M18 = {"values_play": F.index("entertainment"), "values_aesthetics": F.index("aesthetics"),
       "values_sensory_experience": F.index("sensory_pleasure"), "values_durability": F.index("durability"),
       "values_environmental_concern": F.index("environmental_responsibility")}
K_HELD, N_NEG, N_SHUF, N_BOOT, FOLDS, C_REG = 5, 99, 20, 2000, 5, 0.05

INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
BLUE, GREY, RED = "#1b64be", "#9a9a9a", "#b82e2f"
DIVERGING = LinearSegmentedColormap.from_list(
    "bgr", ["#1757ac", "#519ced", "#efefef", "#f07a7b", "#b82e2f"])
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 220,
})


# ---------------------------------------------------------------- loading

def degree(p):
    """Unconditional expected degree in [0, 1]; none/unknown/N/A contribute 0."""
    return (p.get("low", 0) + 2 * p.get("moderate", 0) + 3 * p.get("high", 0)) / 3


def load_products(results_path, meta_path):
    rows = [json.loads(line) for line in open(results_path)]
    ids = [r["product_id"] for r in rows]
    Q = np.array([[degree(r["p"][f]) for f in F] for r in rows])
    meta = {}
    with gzip.open(meta_path, "rt") as fh:
        for line in fh:
            m = json.loads(line)
            meta[m["parent_asin"]] = m
    ms = [meta[i] for i in ids]
    df = pd.DataFrame({
        "id": ids,
        "path": [tuple(m.get("categories") or ["(none)"]) for m in ms],
        "price": pd.to_numeric(pd.Series([m.get("price") for m in ms]), errors="coerce"),
        "n_ratings": pd.to_numeric(pd.Series([m.get("rating_number") for m in ms]), errors="coerce"),
        "avg_rating": pd.to_numeric(pd.Series([m.get("average_rating") for m in ms]), errors="coerce"),
        "words": [len(" ".join(m.get("description") or []).split())
                  + len(" ".join(m.get("features") or []).split()) for m in ms],
    })
    df["leaf"] = [" > ".join(p) for p in df.path]
    df["cat3"] = [p[2] if len(p) > 2 else " > ".join(p) for p in df.path]
    return df, Q


def load_case20(path):
    """Review key 'user:Domain:idx' -> (degree vector, unknown/N/A mass vector) for the 12 values.

    Novelty is a direction question for users: we use P(novelty_preferred) as its degree.
    """
    out = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            key, group = r["case_id"].split("#")
            if group != "values":
                continue
            deg, unk = np.zeros(12), np.zeros(12)
            for j, f in enumerate(F):
                p = r["p"][f]
                if f == "novelty_discovery":
                    deg[j], unk[j] = p["novelty_preferred"], p["unknown"]
                else:
                    deg[j], unk[j] = degree(p), p["unknown"] + p["not_applicable"]
            out[key] = (deg, unk)
    return out


# ---------------------------------------------------------------- split and candidates

def build_split(users, pid_index):
    """Per user: last K featured Electronics items (by time) are held out; history is strictly earlier."""
    split, audit = [], Counter()
    for u in users:
        uid = u["user_id"]
        rows = [(int(r["timestamp"]), i, r) for i, r in enumerate(u["interactions"].get(DOM, []))]
        rows.sort(key=lambda x: (x[0], x[1]))
        feat = [x for x in rows if x[2]["parent_asin"] in pid_index]
        audit["elec_reviews"] += len(rows)
        audit["elec_reviews_featured"] += len(feat)
        held = feat[-K_HELD:]
        cutoff = held[0][0]
        hist = [x for x in feat if x[0] < cutoff]
        hist_items = {pid_index[x[2]["parent_asin"]] for x in hist}
        pos, seen = [], set()
        for ts, i, r in held:
            it = pid_index[r["parent_asin"]]
            if it in hist_items or it in seen:
                audit["held_repeat_dropped"] += 1
                continue
            seen.add(it)
            pos.append((it, float(r["rating"])))
        other = {d: [f"{uid}:{d}:{i}" for i, r in enumerate(rs) if int(r["timestamp"]) < cutoff]
                 for d, rs in u["interactions"].items() if d != DOM}
        split.append(dict(
            uid=uid, cutoff=cutoff, pos=pos,
            hist_items=[pid_index[x[2]["parent_asin"]] for x in hist],
            hist_ratings=[float(x[2]["rating"]) for x in hist],
            hist_keys=[f"{uid}:{DOM}:{x[1]}" for x in hist],
            other_keys=other,
            all_items={pid_index[x[2]["parent_asin"]] for x in feat},
        ))
    return split, audit


def draw(pool, excl, n, rng):
    out, seen = [], set()
    while len(out) < n:
        for c in rng.choice(pool, size=2 * n):
            c = int(c)
            if c not in excl and c not in seen:
                seen.add(c)
                out.append(c)
                if len(out) == n:
                    break
    return out


def sample_candidates(split, items, rng):
    """Return {variant: (cases x 100 item index array, pos first), case_user, case_rating, leaf_share}."""
    by_prefix = defaultdict(list)
    for idx, path in enumerate(items.path):
        for k in range(1, len(path) + 1):
            by_prefix[path[:k]].append(idx)
    by_prefix = {k: np.array(v) for k, v in by_prefix.items()}
    pop_bin = pd.qcut(np.log1p(items.n_ratings.fillna(0)).rank(method="first"), 20, labels=False).to_numpy()
    by_bin = {b: np.flatnonzero(pop_bin == b) for b in range(20)}
    every = np.arange(len(items))
    cands = {"leaf": [], "random": [], "popmatch": []}
    case_user, case_rating, exact_leaf = [], [], 0
    for ui, s in enumerate(split):
        excl = s["all_items"]
        for it, rating in s["pos"]:
            path = items.path[it]
            for k in range(len(path), 0, -1):
                pool = by_prefix[path[:k]]
                if len(pool) - len(excl.intersection(pool.tolist())) >= N_NEG:
                    exact_leaf += k == len(path)
                    break
            cands["leaf"].append([it] + draw(pool, excl, N_NEG, rng))
            cands["random"].append([it] + draw(every, excl, N_NEG, rng))
            cands["popmatch"].append([it] + draw(by_bin[pop_bin[it]], excl, N_NEG, rng))
            case_user.append(ui)
            case_rating.append(rating)
    cands = {k: np.array(v) for k, v in cands.items()}
    return cands, np.array(case_user), np.array(case_rating), exact_leaf / len(case_user)


# ---------------------------------------------------------------- metrics

def case_metrics(S, rng):
    """S: cases x 100 scores, positive in column 0. Random tie-breaking for rank metrics."""
    s0 = S[:, :1]
    auc = ((S[:, 1:] < s0).sum(1) + 0.5 * (S[:, 1:] == s0).sum(1)) / (S.shape[1] - 1)
    J = S + rng.uniform(0, 1e-9, S.shape) * (np.abs(S).max() + 1)
    rank = (J[:, 1:] > J[:, :1]).sum(1)
    hr = (rank < 10).astype(float)
    ndcg = np.where(rank < 10, 1 / np.log2(rank + 2), 0.0)
    return np.stack([ndcg, hr, auc], 1)


def user_metrics(S, case_user, n_users, rng):
    m = case_metrics(S, rng)
    out = np.zeros((n_users, 3))
    np.add.at(out, case_user, m)
    return out / np.bincount(case_user, minlength=n_users)[:, None]


def boot(x, idx):
    """Mean and 95% percentile CI over users; idx: bootstrap user indices (B x n)."""
    means = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------- models

def item_baseline_features(items):
    # Training-interaction popularity is left out on purpose: in this candidate universe it is a
    # sampling artifact (see README), not a usable popularity signal.
    price = items.price.to_numpy()
    logp = np.log1p(np.nan_to_num(price, nan=np.nanmedian(price)))
    return np.stack([
        np.log1p(items.n_ratings.fillna(0).to_numpy()),
        logp, np.isnan(price).astype(float), np.log1p(items.words.to_numpy()),
        items.avg_rating.fillna(items.avg_rating.mean()).to_numpy(),
    ], 1)


def affinity(split, items, cands, case_user, col):
    """Share of the user's history items that share the candidate's category (`leaf` or `cat3`)."""
    codes = pd.factorize(items[col])[0]
    A = np.zeros(cands.shape)
    for ui, s in enumerate(split):
        c = Counter(codes[s["hist_items"]])
        rows = np.flatnonzero(case_user == ui)
        n = max(len(s["hist_items"]), 1)
        A[rows] = np.vectorize(lambda x: c.get(x, 0) / n)(codes[cands[rows]])
    return A


def fit_lr_cv(blocks, case_user, users_in, folds):
    """5-fold CV over users. blocks: list of (cases x 100 x d) arrays. Returns out-of-fold scores, coefs."""
    X = np.concatenate(blocks, 2)
    n, c, d = X.shape
    y = np.zeros((n, c))
    y[:, 0] = 1
    S, coefs = np.zeros((n, c)), []
    for k in range(FOLDS):
        test_users = users_in[folds == k]
        te = np.isin(case_user, test_users)
        tr = ~te & np.isin(case_user, users_in)
        sc = StandardScaler().fit(X[tr].reshape(-1, d))
        lr = LogisticRegression(C=C_REG, max_iter=3000, class_weight="balanced")
        lr.fit(sc.transform(X[tr].reshape(-1, d)), y[tr].ravel())
        S[te] = lr.decision_function(sc.transform(X[te].reshape(-1, d))).reshape(-1, c)
        coefs.append(lr.coef_[0])
    return S, np.mean(coefs, 0)


def diag(P, case_user, Qc):
    """Matched-dimension features p_d * q_d: (cases x 100 x 12); P centered over users."""
    return (P - P.mean(0))[case_user][:, None, :] * Qc


def zlist(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)


def fuse_cv(S_base, Z, case_user, users_in, folds, alphas=(0, 0.1, 0.25, 0.5, 1, 2)):
    """Late fusion z(S_base) + alpha * z(Z) per candidate list; alpha picked on training users by mean AUC."""
    B, Z = zlist(S_base), zlist(Z)
    out, chosen = np.zeros_like(B), []
    for k in range(FOLDS):
        te = np.isin(case_user, users_in[folds == k])
        tr = ~te & np.isin(case_user, users_in)
        auc = [((X := B[tr] + a * Z[tr])[:, 1:] < X[:, :1]).mean() for a in alphas]
        a = alphas[int(np.argmax(auc))]
        out[te] = B[te] + a * Z[te]
        chosen.append(a)
    return out, chosen


def cross(P, case_user, Qc):
    """p (x) q interaction features: (cases x 100 x 144); P centered over users."""
    Pc = P - P.mean(0)
    return (Pc[case_user][:, None, :, None] * Qc[:, :, None, :]).reshape(Qc.shape[0], Qc.shape[1], -1)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    for a in ["reviews", "products", "meta", "case20-electronics", "case20-books", "embeddings"]:
        ap.add_argument(f"--{a}", required=True)
    ap.add_argument("--mixed18", help="per-review mixed18 scores from export_mixed18.py (optional)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    stats = {}

    items, Q = load_products(a.products, a.meta)
    pid_index = {p: i for i, p in enumerate(items.id)}
    users = [json.loads(line) for line in gzip.open(a.reviews, "rt")]
    split, audit = build_split(users, pid_index)
    nU = len(split)

    # ---- T0 audit
    elec = [(u["user_id"], r) for u in users for r in u["interactions"].get(DOM, [])]
    users_per_item = Counter()
    for item, us in pd.DataFrame([(r["parent_asin"], uid) for uid, r in elec]).groupby(0)[1]:
        users_per_item[us.nunique()] += 1
    ts = np.array([int(r["timestamp"]) for _, r in elec]) / 1000
    stats["audit"] = {
        "users": nU,
        "reviews_per_domain": {d: int(sum(len(u["interactions"].get(d, [])) for u in users))
                               for d in ["Books", DOM, "Home_and_Kitchen", "Beauty_and_Personal_Care"]},
        "elec_reviews_per_user_pct_0_10_50_90_100": np.percentile(
            [len(u["interactions"].get(DOM, [])) for u in users], [0, 10, 50, 90, 100]).tolist(),
        "elec_reviews": audit["elec_reviews"], "elec_reviews_with_features": audit["elec_reviews_featured"],
        "elec_unique_items": len({r["parent_asin"] for _, r in elec}),
        "catalog_items": len(items),
        "items_by_number_of_users": {str(k): v for k, v in sorted(users_per_item.items())[:6]},
        "items_with_2plus_users": int(sum(v for k, v in users_per_item.items() if k >= 2)),
        "rating_share": {str(k): round(v / len(elec), 3) for k, v in sorted(Counter(float(r["rating"]) for _, r in elec).items())},
        "time_span": [str(pd.Timestamp(ts.min(), unit="s").date()), str(pd.Timestamp(ts.max(), unit="s").date())],
        "held_out_positives": int(sum(len(s["pos"]) for s in split)),
        "held_repeat_dropped": audit["held_repeat_dropped"],
        "history_elec_items_per_user_median": float(np.median([len(s["hist_items"]) for s in split])),
        "cutoff_year_pct_10_50_90": np.percentile([s["cutoff"] / 1000 / 3.15576e7 + 1970 for s in split], [10, 50, 90]).round(1).tolist(),
    }

    # ---- profiles (history only)
    pop_train = np.zeros(len(items))
    for s in split:
        np.add.at(pop_train, s["hist_items"], 1)
    P = {"RP": np.array([Q[s["hist_items"]].mean(0) for s in split])}
    # Can item-item CF score a held-out item at all? It needs another user's history interaction.
    owners = defaultdict(set)
    for ui, s in enumerate(split):
        for it in s["hist_items"]:
            owners[it].add(ui)
    pos_other = [bool(owners[it] - {ui}) for ui, s in enumerate(split) for it, _ in s["pos"]]
    stats["audit"]["held_out_items_seen_in_other_users_history"] = round(float(np.mean(pos_other)), 3)

    c20e, c20b = load_case20(a.case20_electronics), load_case20(a.case20_books)

    def case_profile(c20, keys_of):
        """Mean value degree over the user's covered history reviews; None if coverage incomplete."""
        prof, unk, ok = np.zeros((nU, 12)), np.zeros((nU, 12)), np.zeros(nU, bool)
        for ui, s in enumerate(split):
            keys = keys_of(s)
            got = [c20[k] for k in keys if k in c20]
            if keys and len(got) == len(keys):
                ok[ui] = True
                prof[ui] = np.mean([g[0] for g in got], 0)
                unk[ui] = np.mean([g[1] for g in got], 0)
        return prof, unk, ok

    P["JEVA-E"], U_e, ok_e = case_profile(c20e, lambda s: s["hist_keys"])
    P["JEVA-B"], U_b, ok_b = case_profile(c20b, lambda s: s["other_keys"].get("Books", []))
    # Uncovered users get the covered-user mean: their centered profile is 0 (no personal signal).
    P["JEVA-E"][~ok_e] = P["JEVA-E"][ok_e].mean(0)
    P["JEVA-B"][~ok_b] = P["JEVA-B"][ok_b].mean(0)
    stats["audit"]["jeva_users_complete"] = {"electronics_history": int(ok_e.sum()), "books_history": int(ok_b.sum())}
    stats["audit"]["jeva_mean_unknown_or_na_mass"] = {
        "electronics": dict(zip(F, U_e[ok_e].mean(0).round(3).tolist())),
        "books": dict(zip(F, U_b[ok_b].mean(0).round(3).tolist()))}
    # Covered users vs the rest (coverage follows user-id order).
    stats["audit"]["covered_vs_rest_elec_reviews_median"] = [
        float(np.median([len(s["hist_items"]) for s, o in zip(split, ok_e) if o])),
        float(np.median([len(s["hist_items"]) for s, o in zip(split, ok_e) if not o]))]

    # mixed18: 5 value scores with a matching product dimension; available for every review.
    m18 = {}
    uindex = {u["user_id"]: i for i, u in enumerate(users)}
    with gzip.open(a.mixed18, "rt") if a.mixed18 else open("/dev/null") as fh:
        for line in fh:
            r = json.loads(line)
            _, _, ui, dom, idx = r["review_id"].split(":")
            m18[(int(ui), dom, int(idx))] = r["s"]
    stats["audit"]["mixed18_reviews"] = len(m18)
    stats["audit"]["mixed18_reviews_with_all_values"] = sum(all(k in v for k in M18) for v in m18.values())

    def m18_profile(keys):
        out = np.full((nU, 12), np.nan)
        for ui, s in enumerate(split):
            parts = [k.split(":") for k in keys(s)]
            vals = [m18.get((uindex[uid], dom, int(i))) for uid, dom, i in parts]
            vals = [v for v in vals if v and all(f in v for f in M18)]
            if vals:
                for f, j in M18.items():
                    out[ui, j] = np.mean([v[f] for v in vals])
        mu = np.nanmean(out, 0)
        mu = np.where(np.isnan(mu), 0, mu)
        # Dimensions without a mixed18 question (and users without reviews) get the mean: centered value 0.
        return np.where(np.isnan(out), mu, out)

    if m18:
        P["M18-E"] = m18_profile(lambda s: s["hist_keys"])
        P["M18-X"] = m18_profile(lambda s: [k for d, ks in s["other_keys"].items() for k in ks])

    emb = np.load(a.embeddings)
    E_item = emb["items"].astype(np.float32)
    e_pos = {p: i for i, p in enumerate(emb["item_ids"])}
    E_item = E_item[[e_pos[p] for p in items.id]]
    r_pos = {k: i for i, k in enumerate(emb["review_keys"])}
    E_rev = emb["reviews"].astype(np.float32)

    def emb_profile(keys):
        v = E_rev[[r_pos[k] for k in keys]].mean(0) if keys else np.zeros(E_rev.shape[1])
        return v / (np.linalg.norm(v) + 1e-9)

    D = {"MiniLM-E": np.array([emb_profile(s["hist_keys"]) for s in split]),
         "MiniLM-X": np.array([emb_profile([k for d, ks in s["other_keys"].items() for k in ks]) for s in split])}

    # ---- candidates
    cands, case_user, case_rating, leaf_share = sample_candidates(split, items, rng)
    stats["audit"]["leaf_candidates_exact_leaf_share"] = round(leaf_share, 3)
    Xb = item_baseline_features(items)
    def derangement(mask):
        # Each covered user gets another covered user's profile; others keep their own.
        p, idx = np.arange(nU), rng.permutation(np.flatnonzero(mask))
        p[idx] = np.roll(idx, 1)
        return p

    perm_sets = {"all": [derangement(np.ones(nU, bool)) for _ in range(N_SHUF)],
                 "JEVA-E": [derangement(ok_e) for _ in range(N_SHUF)],
                 "JEVA-B": [derangement(ok_b) for _ in range(N_SHUF)]}
    perms = perm_sets["all"]
    folds_all = rng.permutation(np.arange(nU) % FOLDS)

    results, user_scores, coefs, alphas_chosen = [], {}, {}, {}

    def record(subset, variant, name, S_or_list):
        lst = S_or_list if isinstance(S_or_list, list) else [S_or_list]
        um = np.mean([user_metrics(S, case_user, nU, rng) for S in lst], 0)
        user_scores[(subset, variant, name)] = um

    subsets = {"all": np.ones(nU, bool), "jeva_e": ok_e, "jeva_b": ok_b}
    for variant, C in cands.items():
        Qc = Q[C]
        aff = np.stack([affinity(split, items, C, case_user, "leaf"),
                        affinity(split, items, C, case_user, "cat3")], 2)
        base_blocks = [Xb[C], Qc, aff]
        # Non-personalized and simple personalized baselines (zero learning).
        record("*", variant, "Random", [rng.uniform(size=C.shape) for _ in range(N_SHUF)])
        record("*", variant, "Popularity (train count)", pop_train[C] + 1e-3 * np.log1p(items.n_ratings.fillna(0).to_numpy())[C])
        record("*", variant, "Amazon rating count", np.log1p(items.n_ratings.fillna(0).to_numpy())[C])
        record("*", variant, "Price (higher first)", np.nan_to_num(items.price.to_numpy(), nan=-1)[C])
        record("*", variant, "Description length", items.words.to_numpy()[C].astype(float))
        record("*", variant, "Category affinity (cat3)", aff[:, :, 1] + 1e-3 * aff[:, :, 0])
        record("*", variant, "Equal weights (sum q)", Qc.sum(2))
        # Zero-learning profile scorers + shuffled controls.
        for name, Pm in P.items():
            mu, perms_p = Pm.mean(0), perm_sets.get(name, perms)
            record("*", variant, f"{name} dot", (Pm[case_user][:, None, :] * Qc).sum(2))
            record("*", variant, f"{name} dot shuffled", [(Pm[p][case_user][:, None, :] * Qc).sum(2) for p in perms_p])
            record("*", variant, f"{name} centered dot", ((Pm - mu)[case_user][:, None, :] * Qc).sum(2))
            record("*", variant, f"{name} centered dot shuffled",
                   [((Pm - mu)[p][case_user][:, None, :] * Qc).sum(2) for p in perms_p])
        for name, Dm in D.items():
            record("*", variant, f"{name} cosine", (Dm[case_user][:, None, :] * E_item[C]).sum(2))
            record("*", variant, f"{name} cosine shuffled",
                   [(Dm[p][case_user][:, None, :] * E_item[C]).sum(2) for p in perms[:5]])
        # Learned models (CV over users within each subset).
        if variant == "popmatch":
            continue
        def cdot(name, p=None):
            Pm = P[name] - P[name].mean(0)
            Pm = Pm if p is None else Pm[p]
            return (Pm[case_user][:, None, :] * Qc).sum(2)

        def cosd(name, p=None):
            Dm = D[name] if p is None else D[name][p]
            return (Dm[case_user][:, None, :] * E_item[C]).sum(2)

        pers = {n: (cdot(n), cdot(n, perm_sets.get(n, perms)[0])) for n in P}
        pers |= {n: (cosd(n), cosd(n, perms[0])) for n in D}
        cos_e = (D["MiniLM-E"][case_user][:, None, :] * E_item[C]).sum(2)[..., None]
        cos_e_sh = (D["MiniLM-E"][perms[0]][case_user][:, None, :] * E_item[C]).sum(2)[..., None]
        for subset, mask in subsets.items():
            users_in = np.flatnonzero(mask)
            folds = folds_all[users_in]
            pe, pb = perm_sets["JEVA-E"][0], perm_sets["JEVA-B"][0]
            models = {"LR base (item + q + category affinity)": base_blocks,
                      "LR base + RP dot": base_blocks + [diag(P["RP"], case_user, Qc).sum(2, keepdims=True)],
                      "LR base + RP dot shuffled": base_blocks + [diag(P["RP"][perms[0]], case_user, Qc).sum(2, keepdims=True)],
                      "LR base + RP diag": base_blocks + [diag(P["RP"], case_user, Qc)],
                      "LR base + RP diag shuffled": base_blocks + [diag(P["RP"][perms[0]], case_user, Qc)],
                      "LR base + RP x q": base_blocks + [cross(P["RP"], case_user, Qc)],
                      "LR base + RP x q shuffled": base_blocks + [cross(P["RP"][perms[0]], case_user, Qc)],
                      "LR base + MiniLM-E": base_blocks + [cos_e],
                      "LR base + MiniLM-E shuffled": base_blocks + [cos_e_sh]}
            if m18 and subset == "all":
                models |= {
                    "LR base + M18-E diag": base_blocks + [diag(P["M18-E"], case_user, Qc)],
                    "LR base + M18-E diag shuffled": base_blocks + [diag(P["M18-E"][perms[0]], case_user, Qc)],
                    "LR base + M18-X diag": base_blocks + [diag(P["M18-X"], case_user, Qc)],
                    "LR base + M18-X diag shuffled": base_blocks + [diag(P["M18-X"][perms[0]], case_user, Qc)],
                    "LR base + RP diag + M18-E diag": base_blocks + [diag(P["RP"], case_user, Qc),
                                                                   diag(P["M18-E"], case_user, Qc)]}
            if subset == "jeva_e":
                models |= {"LR base + JEVA-E dot": base_blocks + [diag(P["JEVA-E"], case_user, Qc).sum(2, keepdims=True)],
                           "LR base + JEVA-E dot shuffled": base_blocks + [diag(P["JEVA-E"][pe], case_user, Qc).sum(2, keepdims=True)],
                           "LR base + JEVA-E diag": base_blocks + [diag(P["JEVA-E"], case_user, Qc)],
                           "LR base + JEVA-E diag shuffled": base_blocks + [diag(P["JEVA-E"][pe], case_user, Qc)],
                           "LR base + RP diag + JEVA-E diag": base_blocks + [diag(P["RP"], case_user, Qc),
                                                                           diag(P["JEVA-E"], case_user, Qc)],
                           "LR base + JEVA-E x q": base_blocks + [cross(P["JEVA-E"], case_user, Qc)],
                           "LR base + JEVA-E x q shuffled": base_blocks + [cross(P["JEVA-E"][perm_sets["JEVA-E"][0]], case_user, Qc)],
                           "LR base + RP x q + JEVA-E x q": base_blocks + [cross(P["RP"], case_user, Qc),
                                                                         cross(P["JEVA-E"], case_user, Qc)]}
            if subset == "jeva_b":
                models |= {"LR base + JEVA-B dot": base_blocks + [diag(P["JEVA-B"], case_user, Qc).sum(2, keepdims=True)],
                           "LR base + JEVA-B dot shuffled": base_blocks + [diag(P["JEVA-B"][pb], case_user, Qc).sum(2, keepdims=True)],
                           "LR base + JEVA-B diag": base_blocks + [diag(P["JEVA-B"], case_user, Qc)],
                           "LR base + JEVA-B diag shuffled": base_blocks + [diag(P["JEVA-B"][pb], case_user, Qc)],
                           "LR base + JEVA-B x q": base_blocks + [cross(P["JEVA-B"], case_user, Qc)],
                           "LR base + JEVA-B x q shuffled": base_blocks + [cross(P["JEVA-B"][perm_sets["JEVA-B"][0]], case_user, Qc)]}
            for name, blocks in models.items():
                S, coef = fit_lr_cv(blocks, case_user, users_in, folds)
                record(subset, variant, name, S)
                coefs[(subset, variant, name)] = coef
                if name.startswith("LR base ("):
                    S_base = S
                print(subset, variant, name, flush=True)
            # Late fusion of the item-only model with one zero-learning personal score.
            for pname, (Z, Zs) in pers.items():
                if pname == "JEVA-E" and subset != "jeva_e" or pname == "JEVA-B" and subset != "jeva_b":
                    continue
                S, al = fuse_cv(S_base, Z, case_user, users_in, folds)
                record(subset, variant, f"Fusion LR base + {pname}", S)
                S, al_s = fuse_cv(S_base, Zs, case_user, users_in, folds)
                record(subset, variant, f"Fusion LR base + {pname} shuffled", S)
                alphas_chosen[f"{subset} | {variant} | {pname}"] = [al, al_s]

    # ---- summarize with user bootstrap
    for subset, mask in subsets.items():
        users_in = np.flatnonzero(mask)
        bidx = np.random.default_rng(1).integers(0, len(users_in), (N_BOOT, len(users_in)))
        for (sub, variant, name), um in user_scores.items():
            if sub not in ("*", subset):
                continue
            if name.startswith("JEVA-E") and subset != "jeva_e" or name.startswith("JEVA-B") and subset != "jeva_b":
                continue
            row = dict(subset=subset, variant=variant, method=name, n_users=len(users_in))
            for j, m in enumerate(["ndcg10", "hr10", "auc"]):
                row[m], row[m + "_lo"], row[m + "_hi"] = boot(um[users_in, j], bidx)
            results.append(row)
    res = pd.DataFrame(results)

    # Paired differences (profile minus its shuffled control, and key model comparisons).
    fusion = [(f"Fusion LR base + {n}", f"Fusion LR base + {n} shuffled")
              for n in ["RP", "MiniLM-E", "MiniLM-X", "JEVA-E", "JEVA-B", "M18-E", "M18-X"]]
    fusion += [(f"Fusion LR base + {n}", "LR base (item + q + category affinity)")
               for n in ["RP", "MiniLM-E", "MiniLM-X", "JEVA-E", "JEVA-B", "M18-E", "M18-X"]]
    pairs = fusion + [("RP centered dot", "RP centered dot shuffled"), ("RP dot", "Equal weights (sum q)"),
             ("JEVA-E centered dot", "JEVA-E centered dot shuffled"),
             ("JEVA-B centered dot", "JEVA-B centered dot shuffled"),
             ("MiniLM-E cosine", "MiniLM-E cosine shuffled"), ("MiniLM-X cosine", "MiniLM-X cosine shuffled"),
             ("M18-E centered dot", "M18-E centered dot shuffled"),
             ("M18-X centered dot", "M18-X centered dot shuffled"),
             ("LR base + M18-E diag", "LR base + M18-E diag shuffled"),
             ("LR base + M18-X diag", "LR base + M18-X diag shuffled"),
             ("LR base + RP diag + M18-E diag", "LR base + RP diag"),
             ("LR base + RP dot", "LR base + RP dot shuffled"),
             ("LR base + JEVA-E dot", "LR base + JEVA-E dot shuffled"),
             ("LR base + JEVA-B dot", "LR base + JEVA-B dot shuffled"),
             ("LR base + RP diag", "LR base + RP diag shuffled"),
             ("LR base + RP diag", "LR base (item + q + category affinity)"),
             ("LR base + JEVA-E diag", "LR base + JEVA-E diag shuffled"),
             ("LR base + RP diag + JEVA-E diag", "LR base + RP diag"),
             ("LR base + JEVA-B diag", "LR base + JEVA-B diag shuffled"),
             ("LR base + MiniLM-E", "LR base (item + q + category affinity)"),
             ("LR base + RP x q", "LR base + RP x q shuffled"),
             ("LR base + RP x q", "LR base (item + q + category affinity)"),
             ("LR base + MiniLM-E", "LR base + MiniLM-E shuffled"),
             ("LR base + JEVA-E x q", "LR base + JEVA-E x q shuffled"),
             ("LR base + RP x q + JEVA-E x q", "LR base + RP x q"),
             ("LR base + JEVA-B x q", "LR base + JEVA-B x q shuffled")]
    diffs = []
    for subset, mask in subsets.items():
        users_in = np.flatnonzero(mask)
        bidx = np.random.default_rng(2).integers(0, len(users_in), (N_BOOT, len(users_in)))
        for variant in cands:
            for x, y in pairs:
                kx = next((k for k in [(subset, variant, x), ("*", variant, x)] if k in user_scores), None)
                ky = next((k for k in [(subset, variant, y), ("*", variant, y)] if k in user_scores), None)
                if kx is None or ky is None:
                    continue
                if "JEVA-E" in x and subset != "jeva_e" or "JEVA-B" in x and subset != "jeva_b":
                    continue
                d = user_scores[kx][users_in] - user_scores[ky][users_in]
                row = dict(subset=subset, variant=variant, a=x, b=y, n_users=len(users_in))
                for j, m in enumerate(["ndcg10", "hr10", "auc"]):
                    row[m], row[m + "_lo"], row[m + "_hi"] = boot(d[:, j], bidx)
                diffs.append(row)
    dif = pd.DataFrame(diffs)
    res.round(4).to_csv(OUT / "results.csv", index=False)
    dif.round(4).to_csv(OUT / "differences.csv", index=False)

    # ---- T2: interpretability
    t2 = {}
    # Review-level: does the extracted author value echo the reviewed product's property?
    rv, pq = [], []
    for s in split:
        for k, it in zip(s["hist_keys"], s["hist_items"]):
            if k in c20e:
                rv.append(c20e[k][0])
                pq.append(Q[it])
    rv, pq = np.array(rv), np.array(pq)
    t2["n_reviews_case20_e"] = len(rv)
    t2["review_value_vs_reviewed_product_spearman"] = {
        f: round(float(spearmanr(rv[:, j], pq[:, j])[0]), 3) for j, f in enumerate(F)}
    mv, mq = [], []
    for s in split:
        for k, it in zip(s["hist_keys"], s["hist_items"]):
            v = m18.get((uindex[s["uid"]], DOM, int(k.split(":")[2])))
            if v and all(f in v for f in M18):
                mv.append([v[f] for f in M18])
                mq.append(Q[it, list(M18.values())])
    if m18:
        mv, mq = np.array(mv), np.array(mq)
        t2["mixed18_review_value_vs_reviewed_product_spearman"] = {
            f: round(float(spearmanr(mv[:, j], mq[:, j])[0]), 3) for j, f in enumerate(M18)}
        t2["m18_e_vs_rp_user_spearman"] = {
            f: round(float(spearmanr(P["M18-E"][:, j], P["RP"][:, j])[0]), 3) for f, j in M18.items()}
        t2["m18_x_vs_rp_user_spearman"] = {
            f: round(float(spearmanr(P["M18-X"][:, j], P["RP"][:, j])[0]), 3) for f, j in M18.items()}
    # User-level: stated values vs revealed preference (mean q of history items), across covered users.
    t2["jeva_e_vs_rp_user_spearman"] = {
        f: round(float(spearmanr(P["JEVA-E"][ok_e, j], P["RP"][ok_e, j])[0]), 3) for j, f in enumerate(F)}
    # Rating contrast: q of items rated 5 minus q of items rated <= 3 in history, vs stated value.
    contrast = np.full((nU, 12), np.nan)
    for ui, s in enumerate(split):
        r = np.array(s["hist_ratings"])
        if (r == 5).sum() >= 3 and (r <= 3).sum() >= 3:
            q = Q[s["hist_items"]]
            contrast[ui] = q[r == 5].mean(0) - q[r <= 3].mean(0)
    m = ok_e & ~np.isnan(contrast[:, 0])
    t2["jeva_e_vs_rating_contrast_spearman"] = {
        "n_users": int(m.sum()),
        **{f: round(float(spearmanr(P["JEVA-E"][m, j], contrast[m, j])[0]), 3) for j, f in enumerate(F)}}
    t2["rating_contrast_mean_over_users"] = {
        "n_users": int((~np.isnan(contrast[:, 0])).sum()),
        **dict(zip(F, np.nanmean(contrast, 0).round(4).tolist()))}

    nb = 5 + 12 + 2  # item baselines, q, category affinity precede the interaction block
    W = {}
    for key in [("all", "leaf", "LR base + RP x q"), ("jeva_e", "leaf", "LR base + JEVA-E x q"),
                ("all", "random", "LR base + RP x q"), ("jeva_e", "random", "LR base + JEVA-E x q")]:
        W[key] = coefs[key][nb:nb + 144].reshape(12, 12)
        top = np.dstack(np.unravel_index(np.argsort(-np.abs(W[key]).ravel())[:8], (12, 12)))[0]
        t2[" | ".join(key) + " top pairs (user dim, product dim, coef)"] = [
            (F[i], F[j], round(float(W[key][i, j]), 3)) for i, j in top]
        t2[" | ".join(key) + " mean diag vs offdiag"] = [
            round(float(np.diag(W[key]).mean()), 4), round(float(W[key][~np.eye(12, dtype=bool)].mean()), 4)]
    names = ["log Amazon rating count", "log price", "price missing", "log description words", "avg rating"] \
        + [f"q {f}" for f in F] + ["affinity leaf", "affinity cat3"]
    for v in ["leaf", "random"]:
        t2[f"LR base coefficients ({v}, all users, standardized)"] = dict(zip(
            names, np.round(coefs[("all", v, "LR base (item + q + category affinity)")], 3).tolist()))
    stats["t2"] = t2
    stats["fusion_alpha_per_fold_real_vs_shuffled"] = alphas_chosen
    json.dump(stats, open(OUT / "stats.json", "w"), indent=1)

    figures(res, dif, W, t2)
    tables(res, dif)
    print(json.dumps(stats["audit"], indent=1))


# ---------------------------------------------------------------- tables

def tables(res, dif):
    """Markdown tables for the README (mean [95% CI] over users)."""
    f = lambda r, m: f"{r[m]:.3f} [{r[m + '_lo']:.3f}, {r[m + '_hi']:.3f}]"
    lines = ["### Table 1. All 323 users: AUC and NDCG@10 (mean over users [95% bootstrap CI])", "",
             "| Method | AUC same-leaf | AUC pop-matched | AUC random | NDCG@10 same-leaf | NDCG@10 random |",
             "|---|---|---|---|---|---|"]
    methods = ["Random", "Amazon rating count", "Price (higher first)", "Description length",
               "Category affinity (cat3)", "Equal weights (sum q)", "RP dot", "RP centered dot",
               "RP centered dot shuffled", "M18-E centered dot", "M18-E centered dot shuffled",
               "M18-X centered dot", "M18-X centered dot shuffled", "MiniLM-E cosine", "MiniLM-E cosine shuffled",
               "MiniLM-X cosine", "MiniLM-X cosine shuffled", "LR base (item + q + category affinity)",
               "LR base + RP diag", "LR base + RP x q", "Fusion LR base + RP", "Fusion LR base + MiniLM-E",
               "Fusion LR base + M18-E", "Fusion LR base + M18-X"]
    r = res[res.subset == "all"]
    for m in methods:
        g = {v: r[(r.method == m) & (r.variant == v)] for v in ["leaf", "popmatch", "random"]}
        if all(x.empty for x in g.values()):
            continue
        cell = lambda v, k: f(g[v].iloc[0], k) if not g[v].empty else "–"
        lines.append(f"| {m} | {cell('leaf', 'auc')} | {cell('popmatch', 'auc')} | {cell('random', 'auc')} | "
                     f"{cell('leaf', 'ndcg10')} | {cell('random', 'ndcg10')} |")
    lines += ["", "### Table 2. Paired differences (A minus B), mean over users [95% paired bootstrap CI]", "",
              "| Users | Negatives | A | B | ΔAUC | ΔNDCG@10 |", "|---|---|---|---|---|---|"]
    for _, d in dif[dif.variant.isin(["leaf", "random"])].iterrows():
        lines.append(f"| {d.subset} ({d.n_users}) | {d.variant} | {d.a} | {d.b} | {f(d, 'auc')} | {f(d, 'ndcg10')} |")
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- figures

def forest(ax, rows, metric, title, ref=None):
    y = np.arange(len(rows))[::-1]
    for yi, (_, r) in zip(y, rows.iterrows()):
        shuffled = "shuffled" in r.method or r.method in ("Random",)
        col = GREY if shuffled else BLUE
        ax.errorbar(r[metric], yi, xerr=[[r[metric] - r[metric + "_lo"]], [r[metric + "_hi"] - r[metric]]],
                    fmt="o", color=col, ms=4.5, lw=1.4, capsize=0)
    ax.set_yticks(y, rows.method)
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=0.8, ls=":")
    ax.set_title(title, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def figures(res, dif, W, t2):
    show = ["Random", "Amazon rating count", "Price (higher first)",
            "Description length", "Category affinity (cat3)", "Equal weights (sum q)",
            "RP dot", "RP centered dot", "RP centered dot shuffled",
            "MiniLM-E cosine", "MiniLM-E cosine shuffled", "MiniLM-X cosine", "MiniLM-X cosine shuffled",
            "M18-E centered dot", "M18-E centered dot shuffled", "M18-X centered dot", "M18-X centered dot shuffled",
            "LR base (item + q + category affinity)", "Fusion LR base + RP", "Fusion LR base + RP shuffled",
            "Fusion LR base + MiniLM-E", "Fusion LR base + MiniLM-E shuffled"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.6), sharey=True)
    for ax, (variant, title) in zip(axes, [("leaf", "Negatives from the same leaf category"),
                                           ("popmatch", "Popularity-matched negatives"),
                                           ("random", "Random negatives")]):
        r = res[(res.subset == "all") & (res.variant == variant)].set_index("method").reindex(show).reset_index()
        forest(ax, r, "auc", title, ref=0.5)
        ax.set_xlabel("AUC (mean over 323 users, 95% bootstrap CI)")
    fig.suptitle("Fig. 1. Ranking a held-out Electronics item against 99 negatives (grey = control)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_ranking_auc.png")
    plt.close(fig)

    # Fig. 2: personalization gain over shuffled control.
    keys = []
    for sub, n, label in [("all", "RP", "Revealed preference (323 users)"),
                          ("all", "M18-E", "mixed18 values, in-domain (323)"),
                          ("all", "M18-X", "mixed18 values, cross-domain (323)"),
                          ("all", "MiniLM-E", "MiniLM, in-domain (323)"),
                          ("all", "MiniLM-X", "MiniLM, cross-domain (323)"),
                          ("jeva_e", "JEVA-E", "JEVA case20, in-domain (65)"),
                          ("jeva_e", "RP", "Revealed preference (same 65)"),
                          ("jeva_b", "JEVA-B", "JEVA case20, from Books (121)"),
                          ("jeva_b", "MiniLM-X", "MiniLM, cross-domain (same 121)")]:
        zero = (f"{n} cosine", f"{n} cosine shuffled") if n.startswith("MiniLM") else \
            (f"{n} centered dot", f"{n} centered dot shuffled")
        keys.append((sub, *zero, f"{label}: alone"))
        keys.append((sub, f"Fusion LR base + {n}", f"Fusion LR base + {n} shuffled", f"{label}: + item model"))
    keys = [k for k in keys if ((dif.subset == k[0]) & (dif.a == k[1]) & (dif.b == k[2])).any()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 1.6 + 0.33 * len(keys)), sharey=True)
    for ax, variant, title in [(axes[0], "leaf", "Same-leaf negatives"), (axes[1], "random", "Random negatives")]:
        y = np.arange(len(keys))[::-1]
        for yi, (sub, a, b, _) in zip(y, keys):
            r = dif[(dif.subset == sub) & (dif.variant == variant) & (dif.a == a) & (dif.b == b)]
            if r.empty:
                continue
            r = r.iloc[0]
            col = BLUE if r.auc_lo > 0 else (RED if r.auc_hi < 0 else GREY)
            ax.errorbar(r.auc, yi, xerr=[[r.auc - r.auc_lo], [r.auc_hi - r.auc]], fmt="o", color=col, ms=4.5, lw=1.4)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(y, [k[3] for k in keys])
        ax.set_title(title, loc="left")
        ax.set_xlabel("AUC difference vs control (95% paired bootstrap CI)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("Fig. 2. Real user profile minus shuffled-user profile. 'alone': zero-learning score; "
                 "'+ item model': fused with the item-only LR.\nBlue: 95% CI above 0; grey: CI includes 0; red: below 0.",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_personalization_gain.png")
    plt.close(fig)

    # Fig. 3: learned interaction weights.
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, key, title in [(axes[0], ("all", "leaf", "LR base + RP x q"), "Revealed preference x product (323 users)"),
                           (axes[1], ("jeva_e", "leaf", "LR base + JEVA-E x q"), "JEVA in-domain x product (65 users)")]:
        w = W[key]
        lim = np.abs(w).max()
        im = ax.imshow(w, cmap=DIVERGING, vmin=-lim, vmax=lim)
        ax.set_xticks(range(12), SHORT, rotation=60, ha="right")
        ax.set_yticks(range(12), SHORT)
        ax.set_xlabel("Product dimension")
        ax.set_ylabel("User dimension")
        ax.set_title(title, loc="left")
        ax.spines[:].set_visible(False)
        fig.colorbar(im, ax=ax, shrink=0.7, label="LR weight (standardized)")
    fig.suptitle("Fig. 3. Learned user x product weights, same-leaf negatives (diagonal = matched dimension)",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_interaction_weights.png")
    plt.close(fig)

    # Fig. 4: do stated values match products?
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    x = np.arange(12)
    series = [(t2["review_value_vs_reviewed_product_spearman"], f"Review value vs reviewed product (review level, {t2['n_reviews_case20_e']} reviews)", "#0e3d7e"),
              (t2["jeva_e_vs_rp_user_spearman"], "User value vs revealed preference (65 users)", "#84b9f3"),
              ({k: v for k, v in t2["jeva_e_vs_rating_contrast_spearman"].items() if k != "n_users"},
               f"User value vs liked-minus-disliked product score ({t2['jeva_e_vs_rating_contrast_spearman']['n_users']} users)", GREY)]
    for i, (d, lab, col) in enumerate(series):
        ax.bar(x + (i - 1) * 0.27, [d[f] for f in F], 0.25, color=col, label=lab)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, SHORT, rotation=30, ha="right")
    ax.set_ylabel("Spearman correlation, same dimension")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Fig. 4. Do extracted user values match the products the user reviews and likes?", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_values_vs_products.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
