"""Pure functions of the EXP-025 cold-start ranking evaluation.

Convention: film columns are ordered by popularity rank (column 0 = most
popular; ties by film id). A stable sort on the negative score therefore breaks
score ties by popularity, then by film id.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

TOP = 10
BOOK_BINS = [(1, 2), (3, 4), (5, 9), (10, 19), (20, None)]


# ---------------------------------------------------------------- data assembly


def positive_pairs(
    ratings: pd.DataFrame,
    users: set[str],
    films: set[str],
    positives: str,
    ts_min: int | None = None,
    ts_max: int | None = None,
) -> pd.DataFrame:
    """Distinct (user, item) positives of `users` on `films` in [ts_min, ts_max)."""
    assert positives in ("all", "liked")
    keep = ratings["user"].isin(users) & ratings["item"].isin(films)
    if positives == "liked":
        keep &= ratings["rating"] >= 4
    if ts_min is not None:
        keep &= ratings["ts"] >= ts_min
    if ts_max is not None:
        keep &= ratings["ts"] < ts_max
    return ratings.loc[keep, ["user", "item"]].drop_duplicates().reset_index(drop=True)


def popularity_order(counts: pd.Series, films: list[str]) -> list[str]:
    """Films by positive count (desc), then film id (asc)."""
    c = counts.reindex(films, fill_value=0)
    frame = pd.DataFrame({"film": films, "count": c.to_numpy()})
    return frame.sort_values(["count", "film"], ascending=[False, True])["film"].tolist()


def binary_matrix(pairs: pd.DataFrame, rows: list[str], cols: list[str]) -> sp.csr_matrix:
    """CSR 0/1 matrix rows x cols from (user, item) pairs; unknown keys must not occur."""
    r = pd.Index(rows).get_indexer(pairs["user"])
    c = pd.Index(cols).get_indexer(pairs["item"])
    assert (r >= 0).all() and (c >= 0).all()
    m = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), len(cols)))
    m.data[:] = 1.0  # duplicates collapse to 1
    return m


# ---------------------------------------------------------------- similarity


def zscore_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column mean and std (std 0 -> 1). Fit on donors only."""
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    return mu, np.where(sd > 0, sd, 1.0)


def l2_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x, dtype=np.float64), where=n > 0)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return l2_rows(a) @ l2_rows(b).T


def binary_cosine(a: sp.csr_matrix, b: sp.csr_matrix) -> np.ndarray:
    """Cosine between rows of two 0/1 sparse matrices (dense result)."""
    inter = (a @ b.T).toarray()
    na = np.sqrt(np.asarray(a.sum(axis=1)).ravel())
    nb = np.sqrt(np.asarray(b.sum(axis=1)).ravel())
    den = np.outer(na, nb)
    return np.divide(inter, den, out=np.zeros_like(inter), where=den > 0)


# ---------------------------------------------------------------- ranking


def topk_rows(scores: np.ndarray, k: int) -> np.ndarray:
    """Per row, the k column indices with the highest score; ties -> lower index."""
    n, m = scores.shape
    k = min(k, m)
    out = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        s = scores[i]
        thr = np.partition(s, m - k)[m - k]
        cand = np.flatnonzero(s >= thr)
        out[i] = cand[np.argsort(-s[cand], kind="stable")[:k]]
    return out


def neighbour_weights(
    sim_top: np.ndarray, top_idx: np.ndarray, n_pos: np.ndarray, k: int, beta: float, n_donors: int
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Sparse weights of the top-k donors with similarity > 0.

    sim_top/top_idx: similarities and donor indices, already ordered best first.
    Weight = sim / n_pos**beta. Returns (W, no_donor mask).
    """
    s = sim_top[:, :k]
    idx = top_idx[:, :k]
    keep = s > 0
    w = np.where(keep, s / n_pos[idx] ** beta, 0.0)
    rows = np.repeat(np.arange(len(s)), keep.sum(axis=1))
    W = sp.csr_matrix((w[keep], (rows, idx[keep])), shape=(len(s), n_donors))
    return W, ~keep.any(axis=1)


def vote_scores(W: sp.csr_matrix, Y: sp.csr_matrix) -> np.ndarray:
    """score(u, film) = sum_v W[u, v] * Y[v, film] (dense)."""
    return (W @ Y).toarray()


def rerank_scores(content: np.ndarray, n_top: int) -> np.ndarray:
    """Keep only the n_top most popular films (first columns), ordered by content."""
    out = np.full_like(content, -np.inf)
    out[:, :n_top] = content[:, :n_top]
    return out


# ---------------------------------------------------------------- metrics


def discounts(k: int = TOP) -> np.ndarray:
    return 1.0 / np.log2(np.arange(k) + 2.0)


def rank_metrics(top: np.ndarray, targets: np.ndarray) -> dict[str, np.ndarray]:
    """Per-user NDCG@k, Recall@k, HR@k. targets: dense bool (n, films), >= 1 per row."""
    n, k = top.shape
    n_t = targets.sum(axis=1)
    assert (n_t > 0).all()
    hits = targets[np.arange(n)[:, None], top]
    d = discounts(k)
    idcg = np.cumsum(d)[np.minimum(n_t, k) - 1]
    return {
        "ndcg": (hits * d).sum(axis=1) / idcg,
        "recall": hits.sum(axis=1) / n_t,
        "hr": (hits.sum(axis=1) > 0).astype(np.float64),
    }


def cross_ndcg(top: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """G[i, j] = NDCG@k of user j's list evaluated on user i's targets."""
    n, k = top.shape
    d = discounts(k)
    n_t = targets.sum(axis=1)
    idcg = np.cumsum(d)[np.minimum(n_t, k) - 1]
    g = np.zeros((n, n))
    for p in range(k):
        g += targets[:, top[:, p]] * d[p]
    return g / idcg[:, None]


def shuffled_control(top: np.ndarray, targets: np.ndarray, n_perm: int = 1000, seed: int = 0) -> dict:
    """Expected NDCG when users get another user's list, and a one-sided permutation p."""
    g = cross_ndcg(top, targets)
    n = len(g)
    observed = float(np.trace(g) / n)
    expected = float((g.sum() - np.trace(g)) / (n * (n - 1)))
    rng = np.random.default_rng(seed)
    perm_means = np.array([g[np.arange(n), rng.permutation(n)].mean() for _ in range(n_perm)])
    p = (1 + int((perm_means >= observed).sum())) / (n_perm + 1)
    return {"observed": observed, "shuffled": expected, "p": p}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean of a - b with a 95% percentile CI over users (same resamples for any pair)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    step = 1000
    for s in range(0, n_boot, step):
        idx = rng.integers(0, n, size=(min(step, n_boot - s), n))
        means[s : s + len(idx)] = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}


def book_bin(n_books: np.ndarray) -> np.ndarray:
    labels = np.empty(len(n_books), dtype=object)
    for lo, hi in BOOK_BINS:
        sel = (n_books >= lo) & ((n_books <= hi) if hi is not None else True)
        labels[sel] = f"{lo}-{hi}" if hi is not None else f"{lo}+"
    return labels
