"""Unit tests for evalcore (hand-computed toy cases)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evalcore as E  # noqa: E402

D = 1.0 / np.log2(np.arange(10) + 2.0)


def test_rank_metrics_hand_computed():
    # 2 users, 12 films; user 0 targets {1, 5, 11}; user 1 target {0}.
    targets = np.zeros((2, 12), dtype=bool)
    targets[0, [1, 5, 11]] = True
    targets[1, 0] = True
    top = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],    # hits at ranks 1 and 5
                    [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]])  # no hit
    m = E.rank_metrics(top, targets)
    dcg0 = 1 / np.log2(2) + 1 / np.log2(6)
    idcg0 = 1 / np.log2(2) + 1 / np.log2(3) + 1 / np.log2(4)
    assert m["ndcg"][0] == pytest.approx(dcg0 / idcg0)
    assert m["recall"][0] == pytest.approx(2 / 3)
    assert m["hr"].tolist() == [1.0, 0.0]
    assert m["ndcg"][1] == 0 and m["recall"][1] == 0


def test_ndcg_ideal_uses_min_targets_10():
    targets = np.zeros((1, 30), dtype=bool)
    targets[0, :20] = True  # 20 targets: ideal DCG over 10 positions
    m = E.rank_metrics(np.arange(10)[None, :], targets)
    assert m["ndcg"][0] == pytest.approx(1.0)
    assert m["recall"][0] == pytest.approx(0.5)


def test_topk_rows_tie_break_lower_index():
    s = np.array([[0.0, 2.0, 1.0, 2.0, 0.0, 0.0]])
    assert E.topk_rows(s, 4).tolist() == [[1, 3, 2, 0]]
    assert E.topk_rows(np.zeros((1, 5)), 3).tolist() == [[0, 1, 2]]


def test_neighbour_voting_k_beta_fallback():
    # 3 donors x 4 films (columns already in popularity order).
    Y = sp.csr_matrix(np.array([[1, 0, 1, 0],
                                [0, 0, 1, 1],
                                [0, 1, 0, 0]], dtype=float))
    n_pos = np.asarray(Y.sum(axis=1)).ravel()  # [2, 2, 1]
    sim = np.array([[0.9, 0.5, 0.8],
                    [0.0, -0.2, 0.0]])  # user 1: no donor with sim > 0
    idx = E.topk_rows(sim, 3)
    sim_top = np.take_along_axis(sim, idx, axis=1)
    assert idx[0].tolist() == [0, 2, 1]

    # k=2, beta=0: donors 0 (0.9) and 2 (0.8).
    W, none = E.neighbour_weights(sim_top, idx, n_pos, k=2, beta=0, n_donors=3)
    s = E.vote_scores(W, Y)
    np.testing.assert_allclose(s[0], [0.9, 0.8, 0.9, 0.0])
    assert none.tolist() == [False, True]
    assert not s[1].any()
    # Film 0 and 2 tie at 0.9 -> lower column (more popular) first; user 1 gets popularity.
    assert E.topk_rows(s, 4).tolist() == [[0, 2, 1, 3], [0, 1, 2, 3]]

    # k=3, beta=1: weights 0.9/2, 0.5/2, 0.8/1.
    W, _ = E.neighbour_weights(sim_top, idx, n_pos, k=3, beta=1, n_donors=3)
    s = E.vote_scores(W, Y)
    np.testing.assert_allclose(s[0], [0.45, 0.8, 0.45 + 0.25, 0.25])
    assert E.topk_rows(s, 4)[0].tolist() == [1, 2, 0, 3]


def test_zscore_fit_on_donors_only():
    donors = np.array([[0.0, 1.0], [2.0, 1.0], [4.0, 1.0]])
    queries = np.array([[100.0, 5.0]])
    mu, sd = E.zscore_fit(donors)
    np.testing.assert_allclose(mu, [2.0, 1.0])
    np.testing.assert_allclose(sd, [np.std([0, 2, 4]), 1.0])  # constant column -> 1
    both_mu, _ = E.zscore_fit(np.vstack([donors, queries]))
    assert not np.allclose(mu, both_mu)  # query values must not move the stats


def test_cosines():
    a = np.array([[1.0, 0.0], [0.0, 0.0]])
    b = np.array([[1.0, 1.0], [2.0, 0.0]])
    np.testing.assert_allclose(E.cosine(a, b), [[1 / np.sqrt(2), 1.0], [0.0, 0.0]])
    qa = sp.csr_matrix(np.array([[1, 1, 0, 0]], dtype=float))
    qb = sp.csr_matrix(np.array([[1, 0, 1, 1], [0, 0, 0, 0]], dtype=float))
    np.testing.assert_allclose(E.binary_cosine(qa, qb), [[1 / np.sqrt(2 * 3), 0.0]])


def test_rerank_keeps_top_popular_only():
    content = np.array([[0.1, 0.5, 0.2, 9.0]])
    assert E.topk_rows(E.rerank_scores(content, 3), 3).tolist() == [[1, 2, 0]]


def test_leak_query_ratings_never_in_votes_or_popularity():
    ratings = pd.DataFrame({
        "user": ["d1", "d1", "q1", "q1", "o1", "q2"],
        "item": ["f1", "f2", "f1", "f3", "f3", "f2"],
        "rating": [5, 2, 5, 5, 4, 1],
        "ts": [1, 2, 3, 4, 5, 6],
    })
    films = {"f1", "f2", "f3"}
    donors, queries = {"d1"}, {"q1", "q2"}
    outside = set(ratings["user"]) - queries
    votes = E.positive_pairs(ratings, donors, films, "all")
    pop = E.positive_pairs(ratings, outside, films, "all")
    assert set(votes["user"]) == {"d1"}
    assert not set(pop["user"]) & queries
    assert pop["item"].value_counts().to_dict() == {"f1": 1, "f2": 1, "f3": 1}
    assert E.popularity_order(pop["item"].value_counts(), sorted(films)) == ["f1", "f2", "f3"]
    liked = E.positive_pairs(ratings, outside, films, "liked")
    assert E.popularity_order(liked["item"].value_counts(), sorted(films)) == ["f1", "f3", "f2"]
    # Natural cohort: votes before the cutoff, targets from the cutoff on.
    assert E.positive_pairs(ratings, donors, films, "all", ts_max=2)["item"].tolist() == ["f1"]
    assert E.positive_pairs(ratings, queries, films, "all", ts_min=4)["item"].tolist() == ["f3", "f2"]


def test_shuffled_control_and_bootstrap():
    targets = np.eye(3, 12, dtype=bool)  # user i likes film i
    top = np.array([[0] + list(range(3, 12))[:9],
                    [1] + list(range(3, 12))[:9],
                    [2] + list(range(3, 12))[:9]])
    r = E.shuffled_control(top, targets, n_perm=200)
    assert r["observed"] == pytest.approx(1.0)
    assert r["shuffled"] == pytest.approx(0.0)
    b = E.paired_bootstrap(np.array([1.0, 1.0, 1.0]), np.zeros(3))
    assert b == {"diff": 1.0, "lo": 1.0, "hi": 1.0}


def test_book_bins():
    assert E.book_bin(np.array([1, 2, 3, 9, 10, 19, 20, 400])).tolist() == [
        "1-2", "1-2", "3-4", "5-9", "10-19", "10-19", "20+", "20+"]
