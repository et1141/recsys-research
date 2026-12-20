"""Synthetic checks for consistency.py: planted r is recovered, shuffled users
give r ~ 0, residualization removes a planted style effect."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consistency as c  # noqa: E402

N_USERS = 4000
RHO = 0.5


def reviews(books: np.ndarray, movies: np.ndarray, per_user: int = 4, noise: float = 0.1,
            seed: int = 1) -> pd.DataFrame:
    """Review-level frame: each review = user value + small noise."""
    rng = np.random.default_rng(seed)
    parts = []
    for domain, values in (("books", books), ("movies", movies)):
        user = np.repeat(np.arange(len(values)), per_user)
        parts.append(pd.DataFrame({"user": user, "domain": domain,
                                   "x": values[user] + noise * rng.standard_normal(len(user))}))
    return pd.concat(parts, ignore_index=True)


def planted_pair(rho: float, n: int = N_USERS, seed: int = 0):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    return z[:, 0], z[:, 1]


def test_planted_correlation_recovered():
    b, m = planted_pair(RHO)
    pair = c.paired(c.domain_means(reviews(b, m), ["x"]), "x")
    s = c.corr_summary(pair["books"].to_numpy(), pair["movies"].to_numpy(), n_boot=300, n_perm=200)
    assert s["n"] == N_USERS
    assert abs(s["r"] - RHO) < 0.04
    assert s["ci"][0] < RHO < s["ci"][1]
    assert s["null"][1] < 0.1 < s["r"]


def test_shuffled_users_give_zero():
    b, m = planted_pair(RHO)
    m = m[np.random.default_rng(5).permutation(len(m))]
    pair = c.paired(c.domain_means(reviews(b, m), ["x"]), "x")
    s = c.corr_summary(pair["books"].to_numpy(), pair["movies"].to_numpy(), n_boot=300, n_perm=200)
    assert abs(s["r"]) < 0.05
    assert s["null"][0] < 0 < s["null"][1]
    assert abs(np.mean(s["null"])) < 0.01


def test_residualization_removes_style_effect():
    rng = np.random.default_rng(2)
    # Independent content per domain; a shared writing style drives both.
    style_b, style_m = planted_pair(0.9, seed=3)
    content_b, content_m = rng.standard_normal((2, N_USERS))
    books, movies = content_b + style_b, content_m + style_m
    raw = c.pearson(books, movies)
    resid = c.pearson(c.residualize(books, style_b[:, None]), c.residualize(movies, style_m[:, None]))
    assert raw > 0.35
    assert abs(resid) < 0.05


def test_style_controlled_r_uses_domain_covariates():
    rng = np.random.default_rng(4)
    style_b, style_m = planted_pair(0.9, seed=6)
    means = {}
    for d, s in (("books", style_b), ("movies", style_m)):
        means[d] = pd.DataFrame({"x": rng.standard_normal(N_USERS) + s,
                                 "log_chars": s,
                                 "author_expertise": rng.standard_normal(N_USERS),
                                 "author_engagement": rng.standard_normal(N_USERS)})
    assert c.pearson(means["books"]["x"], means["movies"]["x"]) > 0.35
    assert abs(c.style_controlled_r(means, "x")["r"]) < 0.05


def test_split_half_matches_reliability():
    # 6 reviews per user, trait var 1, review noise var 1 -> half (3 reviews) r = 1/(1+1/3) = 0.75.
    rng = np.random.default_rng(7)
    trait = rng.standard_normal(N_USERS)
    user = np.repeat(np.arange(N_USERS), 6)
    df = pd.DataFrame({"user": user, "x": trait[user] + rng.standard_normal(len(user))})
    a, b = c.split_half_means(df, ["x"])
    assert len(a) == len(b) == N_USERS
    assert abs(c.pearson(a["x"], b.loc[a.index, "x"]) - 0.75) < 0.03
    assert abs(c.spearman_brown(0.75) - 6 / 7) < 1e-12


def test_others_movie_means_uses_film_profiles_only():
    train = pd.DataFrame({"user": ["u1", "u1", "u1", "u2", "u3"],
                          "domain": ["movies", "movies", "books", "movies", "movies"],
                          "item": ["f1", "f2", "b1", "f1", "f9"],
                          "x": [9.0, 9.0, 9.0, 9.0, 9.0]})  # own values must be ignored
    film = pd.DataFrame({"user": ["r1", "r2", "r3"], "item": ["f1", "f1", "f2"],
                         "x": [0.0, 1.0, 3.0]})
    out = c.others_movie_means(train, film, ["x"])
    assert out.loc["u1", "x"] == (0.5 + 3.0) / 2  # mean over films of film means
    assert out.loc["u2", "x"] == 0.5
    assert "u3" not in out.index  # no film with independent reviews
