"""Similarities, neighbour selection, shuffle and the future-leakage diagnostic."""

import numpy as np
import pytest

from recsysup.core import Graph, Row, StageData
from recsysup.profiles.graph import (
    future_leakage,
    neighbours,
    shuffle_sources,
    similarity_block,
)


def per_type(gate=False):
    return {"similarity": "per_type", "aggregation": {"choice": {"unknown_gate": gate}}}


def cosine(k=20, min_similarity=None, weighting="similarity"):
    graph = {"k": k, "min_similarity": min_similarity, "weighting": weighting}
    return {"similarity": "cosine", "graph": graph}


def test_score_similarity_is_one_minus_normalized_w1():
    profiles = np.array(
        [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 1], [0.5, 0, 0, 0, 0.5]],
        dtype=float,
    )
    sim = similarity_block(profiles, slice(0, 4), [("score", 0, 5, -1)], per_type())
    # W1([1,0,0,0,0], [0,1,0,0,0]) = 1; extremes = 4; extreme vs 50/50 = 2.
    np.testing.assert_allclose(sim[0], [1, 0.75, 0, 0.5])
    np.testing.assert_allclose(sim, sim.T)


def test_choice_bhattacharyya_excludes_unknown_and_optional_gate():
    # Options: x, y, unknown (index 2).
    profiles = np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.2, 0.2, 0.6]])
    layout = [("choice", 0, 3, 2)]
    plain = similarity_block(profiles, slice(0, 3), layout, per_type(gate=False))
    # Known options only, not renormalized: sqrt(.25) + sqrt(0) = 0.5.
    assert plain[0, 1] == pytest.approx(0.5)
    assert plain[0, 2] == pytest.approx(2 * np.sqrt(0.1))
    gated = similarity_block(profiles, slice(0, 3), layout, per_type(gate=True))
    # Row 1 ties unknown with the maximum and row 2 has an unknown argmax.
    assert gated[0, 1] == 0 and gated[0, 2] == 0
    assert gated[0, 0] == pytest.approx(1.0)


def test_per_type_mean_has_equal_feature_weights():
    profiles = np.array([[1, 0, 0, 1, 0, 0], [0, 1, 0, 1, 0, 0]], dtype=float)
    layout = [("score", 0, 3, -1), ("choice", 3, 3, 2)]
    sim = similarity_block(profiles, slice(0, 1), layout, per_type())
    assert sim[0, 1] == pytest.approx((0.5 + 1.0) / 2)


def test_ties_use_ascending_position_and_self_is_excluded():
    profiles = np.ones((4, 2))
    indices, weights = neighbours(profiles, np.ones(4, bool), [], cosine(k=2))
    assert indices.tolist() == [[1, 2], [0, 2], [0, 1], [0, 1]]
    np.testing.assert_allclose(weights, 0.5)


def test_non_positive_similarity_and_missing_evidence_give_no_edges():
    profiles = np.array([[1.0, 0], [-1.0, 0], [0, 1.0], [1.0, 0.1]])
    evidence = np.array([True, True, True, False])
    indices, weights = neighbours(profiles, evidence, [], cosine(k=3))
    assert (weights[0] > 0).sum() == 0  # -1 and 0 are excluded; row 3 has no evidence
    assert not weights[3].any() and not weights[:, :][indices == 3].any()


def test_threshold_uniform_and_similarity_weighting():
    profiles = np.array([[1.0, 0], [1.0, 0.2], [1.0, 1.0], [0.3, 1.0]])
    evidence = np.ones(4, bool)
    sims = similarity_block(profiles, slice(0, 1), [], cosine())[0]
    indices, weights = neighbours(
        profiles, evidence, [], cosine(k=None, min_similarity=0.5)
    )
    keep = [j for j in (1, 2) if sims[j] >= 0.5]
    assert indices.shape[1] == 3 and indices[0, : len(keep)].tolist() == keep
    np.testing.assert_allclose(weights[0, :2], sims[keep] / sims[keep].sum(), rtol=1e-6)
    _, uniform = neighbours(profiles, evidence, [], cosine(k=2, weighting="uniform"))
    np.testing.assert_allclose(uniform, 0.5)


def test_shuffle_permutes_only_users_with_evidence():
    evidence = np.array([True, False, True, True, False, True])
    source = shuffle_sources(evidence, seed=7)
    assert source[~evidence].tolist() == np.flatnonzero(~evidence).tolist()
    assert sorted(source[evidence]) == np.flatnonzero(evidence).tolist()
    assert np.array_equal(source, shuffle_sources(evidence, seed=7))
    assert any(
        not np.array_equal(source, shuffle_sources(evidence, s)) for s in range(5)
    )


def test_future_leakage_counts_edges_and_weight():
    def row(user, time, rid):
        return Row(user, "i", time, rid)

    targets = (row("a", 3, "4"), row("b", 6, "5"), row("c", 9, "6"))
    stage = StageData("d", "m", 1, (), "valid", targets, ("i",))
    tokens = np.array(["a", "b", "c"])
    indices = np.array([[1, 2], [0, 2], [0, 1]])
    weights = np.array([[0.75, 0.25], [1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    graph = Graph(tokens, indices, weights, {})
    # Latest profile review time per graph row.
    latest = np.array([1.0, 5.0, 2.0])
    # Edges: a->b leaks (5 >= 3), a->c (2), b->a, c->a, c->b (5 < 9).
    assert future_leakage(graph, stage, latest) == {"edges": 0.2, "weight": 0.25}
    # Same day as the target counts (day-resolution timestamps): a->c leaks too.
    assert future_leakage(graph, stage, np.array([1.0, 5.0, 3.0])) == {
        "edges": pytest.approx(0.4),
        "weight": pytest.approx(1 / 3),
    }


def test_mix_block_counts_a_part_only_where_both_users_have_evidence():
    from recsysup.profiles.graph import mix_block

    p1 = np.array([[1.0, 0], [1.0, 0], [1.0, 0]])
    p2 = np.array([[0, 1.0], [0, 0], [0, 1.0]])
    e1, e2 = np.ones(3, bool), np.array([True, False, True])
    parts = [(0.25, p1, [], e1, cosine()), (0.75, p2, [], e2, cosine())]
    sim = mix_block(parts, slice(0, 3))
    np.testing.assert_allclose(sim[0], [1.0, 0.25, 1.0])


def test_neighbour_overlap():
    from recsysup.profiles.graph import neighbour_overlap

    tokens = np.array(["u0", "u1", "u2"])
    a = Graph(tokens, np.array([[1, 2], [0, 2], [0, 0]]),
              np.array([[0.5, 0.5], [0.9, 0.1], [0, 0]], np.float32), {})
    b = Graph(tokens, np.array([[1, 0], [2, 0], [1, 0]]),
              np.array([[1.0, 0], [0.5, 0.5], [1.0, 0]], np.float32), {})  # fmt: skip
    result = neighbour_overlap(a, b)
    assert result["users_compared"] == 2  # u2 has no edges in a
    assert result["jaccard_mean"] == pytest.approx((1 / 2 + 1) / 2)
    assert result["shared_weight_mean"] == pytest.approx((0.5 + 1.0) / 2)
    assert result["share_with_any_common"] == 1.0
