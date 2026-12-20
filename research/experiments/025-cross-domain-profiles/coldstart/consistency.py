"""Profile sanity check: are a user's Books and Movies JEV profiles consistent?

TRAIN users (split == train, role == user) have extracted reviews in both domains.
Per user, domain and dimension we take the mean over the user's reviews and
correlate the Books mean with the Movies mean across users. References:

- null: Movies side shuffled across users (random user pairs);
- ceiling: within-domain split-half r, Spearman-Brown corrected to full profiles;
- style control: r after each domain's dimension is residualized on that
  domain's writing-style covariates (log length, author expertise, engagement);
- stated-only: preference axes from reviews where the question is answered;
- genre: per-genre share r and same-user vs random-pair cosine;
- other writers: the Movies side of work properties and genre replaced by the
  mean profile of the same films from independent film reviewers (split == film),
  so the user's own writing is absent from that side.

Usage:
    python consistency.py [--input reviews.parquet] [--output artifacts/consistency.json]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = Path("/Users/adrianwalczak/Files/recsys-research/data/local/exp025-coldstart/reviews.parquet")
DEFAULT_OUTPUT = HERE / "artifacts" / "consistency.json"

AXES = ["pace", "complexity", "intensity", "originality", "tonal_levity",
        "character_vs_plot", "sexual_sensuality", "character_warmth"]
WORK_AXES = ["pace", "complexity", "sensation_intensity", "originality", "tonal_levity",
             "character_vs_plot", "sexual_sensuality", "character_warmth"]
PREFERENCE = [f"preference_{a}" for a in AXES] + ["preference_genre"]
WORK = [f"work_{a}" for a in WORK_AXES]
AUTHOR = ["author_expertise", "author_engagement"]
STYLE = ["log_chars"]
GROUPS = {"preferences": PREFERENCE, "work properties": WORK, "author": AUTHOR, "style": STYLE}
STYLE_COVARIATES = ["log_chars", "author_expertise", "author_engagement"]
DOMAINS = ("books", "movies")

N_BOOT = 2000
N_PERM = 1000
SEED = 0
STATED_MIN_KNOWN = 0.5
CHUNK = 100


# ---------------------------------------------------------------- statistics

def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float) - np.mean(x)
    y = np.asarray(y, float) - np.mean(y)
    den = np.sqrt((x @ x) * (y @ y))
    return float(x @ y / den) if den > 0 else float("nan")


def _rowwise_pearson(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    X = X - X.mean(axis=1, keepdims=True)
    Y = Y - Y.mean(axis=1, keepdims=True)
    num = (X * Y).sum(axis=1)
    den = np.sqrt((X * X).sum(axis=1) * (Y * Y).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def bootstrap_r(x, y, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Pearson r on n_boot resamples of users (with replacement)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, n_boot, CHUNK):
        idx = rng.integers(0, len(x), size=(min(CHUNK, n_boot - start), len(x)))
        out.append(_rowwise_pearson(x[idx], y[idx]))
    return np.concatenate(out)


def permutation_r(x, y, n_perm: int = N_PERM, seed: int = SEED) -> np.ndarray:
    """Pearson r with y shuffled across users (random user pairs)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, n_perm, CHUNK):
        k = min(CHUNK, n_perm - start)
        Y = rng.permuted(np.tile(y, (k, 1)), axis=1)
        out.append(_rowwise_pearson(np.tile(x, (k, 1)), Y))
    return np.concatenate(out)


def corr_summary(x, y, n_boot: int = N_BOOT, n_perm: int = N_PERM, seed: int = SEED) -> dict:
    """r, 95% bootstrap CI over users and the 2.5-97.5% permutation null range."""
    boot = bootstrap_r(x, y, n_boot, seed)
    null = permutation_r(x, y, n_perm, seed)
    return {
        "n": int(len(x)),
        "r": pearson(x, y),
        "ci": [float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))],
        "null": [float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))],
        "null_mean": float(null.mean()),
    }


def residualize(y, X) -> np.ndarray:
    """Residual of OLS of y on X with an intercept."""
    y = np.asarray(y, float)
    A = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def spearman_brown(r: float) -> float:
    return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else float("nan")


def row_cosine(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    num = (A * B).sum(axis=1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


# ---------------------------------------------------------------- profiles

def load(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """TRAIN user reviews (with log_chars) and independent film-reviewer reviews."""
    df = pd.read_parquet(path)
    train = df[(df["split"] == "train") & (df["role"] == "user")].copy()
    train["log_chars"] = np.log(train["chars"].astype(float))
    film = df[df["split"] == "film"]
    if set(film["user"]) & set(train["user"]):
        raise ValueError("film reviewers overlap TRAIN users")
    return train, film


def others_movie_means(train: pd.DataFrame, film: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Per TRAIN user: mean over the user's films of each film's profile written by
    independent film reviewers. Films without such reviews are skipped."""
    film_profile = film.groupby("item")[cols].mean()
    movies = train.loc[train["domain"] == "movies", ["user", "item"]]
    return movies.join(film_profile, on="item").groupby("user")[cols].mean().dropna(how="all")


def domain_means(df: pd.DataFrame, cols: list[str]) -> dict[str, pd.DataFrame]:
    """Per domain: user x column mean over the user's reviews (NaN skipped)."""
    return {d: df[df["domain"] == d].groupby("user")[cols].mean() for d in DOMAINS}


def paired(means: dict[str, pd.DataFrame], col: str) -> pd.DataFrame:
    """Users with a finite value in both domains: columns books, movies."""
    both = pd.concat({d: means[d][col] for d in DOMAINS}, axis=1, join="inner")
    return both.dropna()


def split_half_means(df: pd.DataFrame, cols: list[str], seed: int = SEED):
    """Random half split of each user's reviews (users with >= 2 reviews).

    Returns per-user means of half A and half B (both indexed by user).
    """
    rng = np.random.default_rng(seed)
    counts = df.groupby("user")["user"].transform("size")
    d = df[counts >= 2].copy()
    d["_key"] = rng.random(len(d))
    d = d.sort_values(["user", "_key"])
    k = d.groupby("user")["user"].transform("size")
    half_a = d.groupby("user").cumcount() < k // 2
    return d[half_a].groupby("user")[cols].mean(), d[~half_a].groupby("user")[cols].mean()


def style_controlled_r(means: dict[str, pd.DataFrame], col: str) -> dict:
    """r after residualizing each domain's value on that domain's style covariates."""
    if col in STYLE_COVARIATES:
        return {"n": 0, "r": float("nan")}
    resid = {}
    for d in DOMAINS:
        m = means[d][[col] + STYLE_COVARIATES].dropna()
        resid[d] = pd.Series(residualize(m[col], m[STYLE_COVARIATES]), index=m.index)
    both = pd.concat(resid, axis=1, join="inner")
    return {"n": int(len(both)), "r": pearson(both["books"], both["movies"])}


def stated_only_r(df: pd.DataFrame, col: str) -> dict | None:
    known = f"known_{col}"
    if known not in df.columns:
        return None
    sub = df[df[known] > STATED_MIN_KNOWN]
    pair = paired(domain_means(sub, [col]), col)
    if len(pair) < 3:
        return {"n": int(len(pair)), "r": float("nan")}
    return corr_summary(pair["books"].to_numpy(), pair["movies"].to_numpy())


# ---------------------------------------------------------------- analysis

def genre_columns(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.columns if c.startswith("genre_"))


def analyze(df: pd.DataFrame, film: pd.DataFrame | None = None, seed: int = SEED) -> dict:
    dims = [c for cols in GROUPS.values() for c in cols]
    missing = [c for c in dims + ["chars", "domain", "user"] if c not in df.columns]
    if missing:
        raise KeyError(f"missing columns: {missing}")
    means = domain_means(df, dims)
    halves = {d: split_half_means(df[df["domain"] == d], dims, seed) for d in DOMAINS}
    gcols = genre_columns(df)
    others = None if film is None else others_movie_means(df, film, WORK + gcols)

    rows = []
    for group, cols in GROUPS.items():
        for col in cols:
            pair = paired(means, col)
            row = {"dimension": col, "group": group}
            row.update(corr_summary(pair["books"].to_numpy(), pair["movies"].to_numpy(),
                                    seed=seed))
            row["style_controlled"] = style_controlled_r(means, col)
            sh = {}
            for d in DOMAINS:
                a, b = halves[d]
                ab = pd.concat({"a": a[col], "b": b[col]}, axis=1, join="inner").dropna()
                r_half = pearson(ab["a"], ab["b"])
                sh[d] = {"n": int(len(ab)), "r": r_half, "spearman_brown": spearman_brown(r_half)}
            row["split_half"] = sh
            sb = [sh[d]["spearman_brown"] for d in DOMAINS]
            row["ceiling"] = float(np.sqrt(sb[0] * sb[1])) if min(sb) > 0 else float("nan")
            row["stated_only"] = stated_only_r(df, col) if group == "preferences" else None
            row["other_writers"] = None
            if others is not None and col in WORK:
                po = paired({"books": means["books"], "movies": others}, col)
                row["other_writers"] = corr_summary(po["books"].to_numpy(),
                                                    po["movies"].to_numpy(), seed=seed)
            rows.append(row)

    result = {"dimensions": rows}
    if gcols:
        gmeans = domain_means(df, gcols)
        result["genre"] = analyze_genre(gmeans, gcols, seed)
        if others is not None:
            result["genre_other_writers"] = analyze_genre(
                {"books": gmeans["books"], "movies": others[gcols]}, gcols, seed)
    return result


def analyze_genre(means: dict[str, pd.DataFrame], gcols: list[str], seed: int = SEED) -> dict:
    users = means["books"].dropna().index.intersection(means["movies"].dropna().index)
    B = means["books"].loc[users, gcols]
    M = means["movies"].loc[users, gcols]
    per_genre = []
    for g in gcols:
        row = {"genre": g.removeprefix("genre_"),
               "mean_share_books": float(B[g].mean()),
               "mean_share_movies": float(M[g].mean())}
        row.update(corr_summary(B[g].to_numpy(), M[g].to_numpy(), seed=seed))
        per_genre.append(row)

    Bv, Mv = B.to_numpy(), M.to_numpy()
    same = float(np.nanmean(row_cosine(Bv, Mv)))
    rng = np.random.default_rng(seed)
    rand = np.array([np.nanmean(row_cosine(Bv, Mv[rng.permutation(len(Mv))]))
                     for _ in range(N_PERM)])
    cosine = {"n": int(len(users)), "same_user": same, "random_pairs_mean": float(rand.mean()),
              "random_pairs_range": [float(np.percentile(rand, 2.5)),
                                     float(np.percentile(rand, 97.5))]}
    return {"per_genre": per_genre, "cosine": cosine}


def describe(df: pd.DataFrame) -> dict:
    per_user = df.groupby(["domain", "user"]).size()
    users = {d: set(df.loc[df["domain"] == d, "user"]) for d in DOMAINS}
    return {
        "n_reviews": {d: int((df["domain"] == d).sum()) for d in DOMAINS},
        "n_users": {d: len(users[d]) for d in DOMAINS},
        "n_users_both": len(users["books"] & users["movies"]),
        "reviews_per_user_median": {d: float(per_user[d].median()) for d in DOMAINS},
        "users_with_2plus_reviews": {d: int((per_user[d] >= 2).sum()) for d in DOMAINS},
    }


def _clean(obj):
    """Replace NaN/inf with None so the JSON is valid."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args()

    df, film = load(args.input)
    result = {
        "meta": {
            "input": str(args.input),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "filter": "split == train and role == user",
            "n_boot": N_BOOT, "n_perm": N_PERM, "seed": SEED,
            "stated_min_known": STATED_MIN_KNOWN,
            "style_covariates": STYLE_COVARIATES,
            "ceiling": "sqrt(SB(r_half_books) * SB(r_half_movies)), SB = Spearman-Brown 2r/(1+r)",
            "other_writers": "Movies side = mean over the user's films of the film profile from "
                             "independent film reviewers (split == film)",
            "n_film_reviews": int(len(film)), "n_film_reviewers": int(film["user"].nunique()),
            **describe(df),
        },
        **analyze(df, film),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_clean(result), indent=2) + "\n")
    print(f"wrote {args.output}")
    for row in result["dimensions"]:
        st = row["stated_only"]
        print(f"{row['dimension']:28s} n={row['n']:6d} r={row['r']:+.3f} "
              f"[{row['ci'][0]:+.3f},{row['ci'][1]:+.3f}] null=[{row['null'][0]:+.3f},"
              f"{row['null'][1]:+.3f}] style={row['style_controlled']['r']:+.3f} "
              f"half B/M={row['split_half']['books']['r']:+.3f}/"
              f"{row['split_half']['movies']['r']:+.3f} ceil={row['ceiling']:+.3f}"
              + (f" stated={st['r']:+.3f} (n={st['n']})" if st else "")
              + (f" others={ow['r']:+.3f} (n={ow['n']})" if (ow := row["other_writers"]) else ""))
    for key in ("genre", "genre_other_writers"):
        g = result.get(key)
        if g:
            print(key, "cosine", g["cosine"])
            for r in g["per_genre"]:
                print(f"  {r['genre']:34s} r={r['r']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] "
                      f"null=[{r['null'][0]:+.3f},{r['null'][1]:+.3f}]")


if __name__ == "__main__":
    main()
