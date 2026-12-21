"""Exploratory analysis of the LLM-extracted (JEV) review features, EXP-025.

Computes every number behind the figures and writes artifacts/eda.json.

    /Users/adrianwalczak/Files/recsys-research/.venv/bin/python eda.py

Terms: q is the signed answer in [-1, 1] with unknown counted as 0; known_q = 1 - P(unknown).
An answer is "stated" when known_q > 0.5; its score is then q / known_q.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = Path(
    "/Users/adrianwalczak/Files/recsys-research/data/local/exp025-coldstart/reviews.parquet"
)
AXES = [
    "pace",
    "complexity",
    "intensity",
    "originality",
    "tonal_levity",
    "character_vs_plot",
    "sexual_sensuality",
    "character_warmth",
]
WORK = {
    a: "work_sensation_intensity" if a == "intensity" else f"work_{a}" for a in AXES
}
PREF = {a: f"preference_{a}" for a in AXES}
SIGNED = [
    *WORK.values(),
    *PREF.values(),
    "preference_genre",
    "author_expertise",
    "author_engagement",
]
QUESTIONS = ["work_genre", *SIGNED]
DOMAINS = ["books", "movies"]
STATED = 0.5
CLEAR = 0.4
GROUP_CAP = 50  # one reviewer wrote 16,000 reviews; no group may dominate an ICC
SIZES = [1, 2, 5, 10, 20]
N_DRAWS = 20
N_BOOT = 1000
N_NULL = 200


# ---------------------------------------------------------------- statistics


def icc1(y, groups) -> float:
    """One-way random-effects ICC(1) for groups of unequal size (>= 2 rows each)."""
    y = np.asarray(y, float)
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    n = np.bincount(g).astype(float)
    k, total = len(n), n.sum()
    means = np.bincount(g, y) / n
    msb = (n * (means - y.mean()) ** 2).sum() / (k - 1)
    msw = ((y - means[g]) ** 2).sum() / (total - k)
    n0 = (total - (n**2).sum() / total) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def leave_one_out_residual(y, groups) -> np.ndarray:
    """y minus the mean of the OTHER rows of its group; NaN for groups of one."""
    y = np.asarray(y, float)
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    n = np.bincount(g)[g]
    total = np.bincount(g, y)[g]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1, y - (total - y) / (n - 1), np.nan)


def cluster_means(y, cell, users, n_cells, rng, n_boot=N_BOOT):
    """Cell means and their bootstrap draws (users resampled with replacement)."""
    _, u = np.unique(np.asarray(users), return_inverse=True)
    k = u.max() + 1
    code = u * n_cells + cell
    s = np.bincount(code, y, k * n_cells).reshape(k, n_cells)
    c = np.bincount(code, minlength=k * n_cells).reshape(k, n_cells).astype(float)
    w = np.stack(
        [np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n_boot)]
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return s.sum(0) / c.sum(0), (w @ s) / (w @ c), c.sum(0).astype(int)


def ols_last(y, x, users=None, rng=None, n_boot=N_BOOT):
    """Last OLS coefficient of y on the columns of x, and its draws over resampled users."""
    m = x.shape[1]
    beta = float(np.linalg.solve(x.T @ x, x.T @ y)[-1])
    if users is None:
        return beta, None
    _, u = np.unique(np.asarray(users), return_inverse=True)
    k = u.max() + 1
    xx = np.stack(
        [np.bincount(u, x[:, i] * x[:, j], k) for i in range(m) for j in range(m)],
        axis=1,
    )
    xy = np.stack([np.bincount(u, x[:, i] * y, k) for i in range(m)], axis=1)
    w = np.stack(
        [np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(n_boot)]
    )
    draws = np.linalg.solve((w @ xx).reshape(-1, m, m), (w @ xy)[..., None])[:, -1, 0]
    return beta, draws


def interaction_slope(y, p, f, users=None, rng=None, n_boot=N_BOOT):
    """OLS y ~ 1 + p + f + p*f. Returns the p*f slope and its draws over users."""
    return ols_last(
        y, np.column_stack([np.ones_like(p), p, f, p * f]), users, rng, n_boot
    )


def controlled_slope(y, p, f, base, users, rng, n_boot=N_BOOT):
    """p*f slope inside users, with the film's mean rating and its product with p controlled."""
    _, u = np.unique(np.asarray(users), return_inverse=True)
    n = np.bincount(u)
    centre = lambda v: v - (np.bincount(u, v) / n)[u]
    x = np.column_stack([centre(v) for v in (f, base, p * base, p * f)])
    return ols_last(centre(y), x, users, rng, n_boot)


def split_profile_r(values, users, n, rng, n_draws=N_DRAWS) -> np.ndarray:
    """Across-user r between means over two disjoint random sets of n reviews (one r per column)."""
    _, u = np.unique(np.asarray(users), return_inverse=True)
    k = u.max() + 1
    sizes = np.bincount(u)
    if sizes.min() < 2 * n:
        raise ValueError("every user needs at least 2n reviews")
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    out = []
    for _ in range(n_draws):
        order = np.lexsort((rng.random(len(u)), u))
        pick = lambda off, order=order: values[
            order[(starts[:, None] + off + np.arange(n)).ravel()]
        ]
        a = pick(0).reshape(k, n, -1).mean(1)
        b = pick(n).reshape(k, n, -1).mean(1)
        a, b = a - a.mean(0), b - b.mean(0)
        out.append((a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0)))
    return np.mean(out, axis=0)


def ci(draws) -> list[float]:
    return [float(v) for v in np.nanpercentile(draws, [2.5, 97.5])]


# ---------------------------------------------------------------- data


def load(path: Path) -> tuple[pd.DataFrame, int]:
    df = pd.read_parquet(path)
    # The same text posted on two product pages would count as two agreeing reviews.
    copies = df.duplicated(["user", "domain", "timestamp", "chars", "rating"])
    df = df[~copies].reset_index(drop=True)
    for q in SIGNED:
        known = df[f"known_{q}"]
        df[f"s_{q}"] = (df[q] / known).where(known > STATED)
    return df, int(copies.sum())


def counts(df):
    g = df.groupby(["split", "domain"])
    t = g.agg(
        reviews=("user", "size"), users=("user", "nunique"), items=("item", "nunique")
    )
    return t.reset_index().to_dict("records")


def summary(df):
    """Stated share, and mean/sd of the stated score, per question and domain."""
    length = pd.qcut(df.chars, 4, labels=False)
    out = {}
    for q in QUESTIONS:
        row = {}
        stated = df[f"known_{q}"] > STATED
        for d in DOMAINS:
            m = df.domain == d
            row[d] = {
                "stated_share": float(stated[m].mean()),
                "stated_share_train": float(stated[m & (df.split == "train")].mean()),
            }
            if q in SIGNED:
                s = df.loc[m, f"s_{q}"]
                row[d] |= {
                    "mean": float(s.mean()),
                    "sd": float(s.std()),
                    "clear_share_of_stated": float(
                        (s.abs() >= CLEAR).sum() / s.notna().sum()
                    ),
                }
        row["stated_share_by_length_quartile"] = stated.groupby(length).mean().tolist()
        out[q] = row
    return out


# ---------------------------------------------------------------- questions


def work_vs_reader(df, rng):
    """ICC(1) of the stated score within an item and, item-adjusted, within a user."""
    out = {}
    for d in DOMAINS:
        for kind, cols in (("work", WORK), ("preference", PREF)):
            for a in AXES:
                x = df.loc[df.domain == d, ["item", "user", f"s_{cols[a]}"]].dropna()
                x.columns = ["item", "user", "y"]
                x["r"] = leave_one_out_residual(x.y, x.item)
                x["r5"] = x.r.where(x.groupby("item").y.transform("size") > 5)
                row = {}
                for name, by, col in (
                    ("item", "item", "y"),
                    ("user", "user", "r"),
                    ("user_items_with_5_other_reviews", "user", "r5"),
                    ("user_not_item_adjusted", "user", "y"),
                ):
                    z = x[[by, col]].dropna().sample(frac=1, random_state=0)
                    z = z[z.groupby(by).cumcount() < GROUP_CAP]
                    z = z[z.groupby(by)[by].transform("size") >= 2]
                    y = z[col].to_numpy()
                    row[name] = {
                        "icc": icc1(y, z[by]),
                        "icc_shuffled": icc1(rng.permutation(y), z[by]),
                        "reviews": len(z),
                        "groups": int(z[by].nunique()),
                    }
                out.setdefault(d, {}).setdefault(kind, {})[a] = row
    return out


def genre_profile(df):
    genres = [c for c in df if c.startswith("genre_")]
    x = df[df.known_work_genre > STATED]
    top = x[genres].idxmax(axis=1).str.removeprefix("genre_")
    out = {}
    for d in DOMAINS:
        m = x.domain == d
        out[d] = {
            "domain_mean": {a: float(x.loc[m, f"s_{WORK[a]}"].mean()) for a in AXES}
        }
        out[d]["genres"] = {}
        for g, z in x[m].groupby(top[m]):
            if len(z) < 300:
                continue
            s = z[[f"s_{WORK[a]}" for a in AXES]]
            out[d]["genres"][g] = {
                "reviews": len(z),
                "mean": dict(zip(AXES, s.mean().tolist(), strict=True)),
                "stated": dict(zip(AXES, s.notna().sum().tolist(), strict=True)),
            }
    return out


def match_same_review(df, rng):
    out = {}
    for a in AXES:
        w, p = df[f"s_{WORK[a]}"], df[f"s_{PREF[a]}"]
        m = (w.abs() >= CLEAR) & (p.abs() >= CLEAR)
        x, w, p = df[m], w[m] > 0, p[m] > 0
        same = (w == p).to_numpy().astype(int)
        mean, draws, n = cluster_means(x.rating.to_numpy(), same, x.user, 2, rng)
        cells = x.rating.groupby([w.rename("w"), p.rename("p")]).agg(["mean", "size"])
        cell = {
            f"work_{'high' if i else 'low'}_wants_{'high' if j else 'low'}": {
                "rating": float(r["mean"]),
                "n": int(r["size"]),
            }
            for (i, j), r in cells.iterrows()
        }
        out[a] = {
            "same": {"rating": mean[1], "ci": ci(draws[:, 1]), "n": int(n[1])},
            "opposite": {"rating": mean[0], "ci": ci(draws[:, 0]), "n": int(n[0])},
            "gap": mean[1] - mean[0],
            "gap_ci": ci(draws[:, 1] - draws[:, 0]),
            "cells": cell,
        }
    return out


def match_independent(df, rng):
    """Books preference of a user x film property written by other people -> rating."""
    film = df[df.split == "film"]
    train = df[df.split == "train"]
    books = train[train.domain == "books"]
    base = film.groupby("item").rating.mean()
    r = train.loc[train.domain == "movies", ["user", "item", "rating"]]
    r = r.assign(y=r.rating - r.item.map(base)).dropna(subset=["y"])

    def side(frame, by, col, minimum):
        g = frame.groupby(by)[col].agg(["mean", "count"])
        g = g.loc[g["count"] >= minimum, "mean"]
        return (g - g.mean()) / g.std()

    def fit(taste, prop, null=True):
        x = r.assign(p=r.user.map(taste), f=r.item.map(prop)).dropna()
        y, p, f = (x[c].to_numpy() for c in ("y", "p", "f"))
        slope, draws = interaction_slope(y, p, f, x.user, rng)
        quality = x.item.map(base).to_numpy()
        strict, strict_draws = controlled_slope(
            y, p, f, quality - base.mean(), x.user, rng
        )
        res = {
            "reviews": len(x),
            "users": int(x.user.nunique()),
            "films": int(x.item.nunique()),
            "slope": slope,
            "ci": ci(draws),
            "slope_controlled": strict,
            "slope_controlled_ci": ci(strict_draws),
        }
        prod = p * f
        lo, hi = np.quantile(prod, [0.25, 0.75])
        keep = (prod <= lo) | (prod >= hi)
        mean, d, n = cluster_means(
            y[keep], (prod[keep] >= hi).astype(int), x.user.to_numpy()[keep], 2, rng
        )
        res["quartiles"] = {
            "bottom": {"residual": mean[0], "ci": ci(d[:, 0]), "n": int(n[0])},
            "top": {"residual": mean[1], "ci": ci(d[:, 1]), "n": int(n[1])},
            "gap": mean[1] - mean[0],
            "gap_ci": ci(d[:, 1] - d[:, 0]),
        }
        if null:
            uniq, u = np.unique(x.user.to_numpy(), return_inverse=True)
            t = taste.loc[uniq].to_numpy()
            null_s = [
                interaction_slope(y, rng.permutation(t)[u], f)[0] for _ in range(N_NULL)
            ]
            res["null"] = {
                "mean": float(np.mean(null_s)),
                "range": ci(null_s),
                "p_two_sided": float(
                    (1 + np.sum(np.abs(null_s) >= abs(slope))) / (1 + N_NULL)
                ),
            }
        return res

    out = {}
    for a in AXES:
        prop = side(film, "item", f"s_{WORK[a]}", 5)
        out[a] = {
            "stated_preference": fit(side(books, "user", f"s_{PREF[a]}", 2), prop),
            # Reference: taste read from what the user's books are like, not from stated likes.
            "books_read": fit(side(books, "user", f"s_{WORK[a]}", 2), prop),
        }
    return out


def reviews_needed(df, rng):
    x = df[(df.split == "train") & (df.domain == "books")]
    x = x[x.groupby("user").user.transform("size") >= 2 * max(SIZES)]
    out = {"users": int(x.user.nunique()), "sizes": SIZES, "work": {}, "preference": {}}
    cols = [*WORK.values(), *PREF.values()]
    vals = x[cols].to_numpy()
    r = np.stack([split_profile_r(vals, x.user, n, rng) for n in SIZES])
    for i, a in enumerate(AXES):
        out["work"][a] = r[:, i].tolist()
        out["preference"][a] = r[:, i + len(AXES)].tolist()
    return out


def preference_work_correlation(df):
    out = {}
    for a in AXES:
        s = df[["rating", f"s_{WORK[a]}", f"s_{PREF[a]}"]].dropna()
        s.columns = ["rating", "w", "p"]
        by_star = {int(k): float(z.w.corr(z.p)) for k, z in s.groupby("rating")}
        out[a] = {"n": len(s), "r": float(s.w.corr(s.p)), "r_by_star_rating": by_star}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, default=HERE / "artifacts" / "eda.json")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    df, copies = load(args.input)
    result = {
        "notes": {
            "stated": "known_q > 0.5; score = q / known_q",
            "copied_reviews_removed": copies,
            "work_vs_reader": "ICC(1); user ICC is on scores minus the mean of the other "
            f"reviews of the same item; at most {GROUP_CAP} random reviews per group.",
            "match_same_review": "Both answers come from the same text as the rating, so this "
            "is a consistency check and not a prediction. CIs resample users.",
            "match_independent": "Preference: user's Books reviews. Film property and film mean "
            "rating: other reviewers. Slope: stars per 1 SD x 1 SD, main effects included. "
            "slope_controlled "
            "compares films inside one user and controls film mean rating and its product with "
            "the preference. books_read uses the user's mean work score instead of the stated preference.",
            "reviews_needed": "Mean of q (unknown = 0) over n reviews, two disjoint sets.",
        },
        "counts": counts(df),
        "summary": summary(df),
        "work_vs_reader": work_vs_reader(df, rng),
        "genre_profile": genre_profile(df),
        "match_same_review": match_same_review(df, rng),
        "match_independent": match_independent(df, rng),
        "reviews_needed": reviews_needed(df, rng),
        "preference_work_correlation": preference_work_correlation(df),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
