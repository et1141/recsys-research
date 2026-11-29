"""Analytical checks for the 18-feature mixed profile graph."""

import numpy as np
import pytest

from recsysup.data.mixed_profiles import affinity_blocks, align_graph, build_graph


def profiles(n=4):
    metadata = [
        {
            "id": f"s{i}",
            "type": "score",
            "categories": list("01234"),
            "unknown_index": -1,
        }
        for i in range(18)
    ]
    probabilities = np.zeros((n, 18, 14), dtype=np.float32)
    probabilities[:, :, 0] = 1
    return metadata, probabilities


def test_ordinal_distance_uses_order_and_full_distribution():
    metadata, p = profiles()
    p[1:, :, 0] = 0
    p[1, :, 1] = 1
    p[2, :, 4] = 1
    p[3, :, 0] = 0.5
    p[3, :, 4] = 0.5
    affinities, _ = affinity_blocks(p, metadata, 0, 1)
    np.testing.assert_allclose(affinities[0], [1, 0.75, 0, 0.5])


def test_unknown_is_gated_and_known_mass_is_not_renormalized():
    _, p = profiles(5)
    metadata = [
        {
            "id": f"c{i}",
            "type": "choice",
            "categories": ["yes", "unknown", "no"],
            "unknown_index": 1,
        }
        for i in range(18)
    ]
    p[:] = 0
    for row, distribution in enumerate(
        ([0.8, 0.2, 0], [0.8, 0.2, 0], [0.3, 0.6, 0.1], [0.5, 0.5, 0], [0, 0, 1])
    ):
        p[row, :, :3] = distribution
    affinities, _ = affinity_blocks(p, metadata, 0, 1)
    np.testing.assert_allclose(affinities[0], [0.8, 0.8, 0, 0, 0], atol=1e-7)


def test_fixed_denominator_is_18():
    metadata, p = profiles(2)
    p[1, :17, 0] = 0
    p[1, :17, 4] = 1
    affinities, _ = affinity_blocks(p, metadata, 0, 1)
    assert affinities[0, 1] == pytest.approx(1 / 18)


def test_ties_follow_tokens_and_alignment_includes_padding():
    metadata, p = profiles()
    users = np.array(["z", "b", "a", "c"])
    graph, _ = build_graph(users, p, metadata, k=2, block_size=1)
    assert users[graph["indices"][0]].tolist() == ["a", "b"]
    assert np.all(graph["indices"] != np.arange(4)[:, None])
    np.testing.assert_allclose(graph["weights"].sum(1), 1)
    indices, weights = align_graph(graph, ["[PAD]", "c", "z", "a", "b"])
    assert np.all(weights[0] == 0)
    assert indices[2].tolist() == [3, 4]
    assert np.all(weights[indices == 0] == 0)
    blocked, _ = build_graph(users, p, metadata, k=2, block_size=3)
    for key in ("indices", "weights", "raw_affinity"):
        np.testing.assert_array_equal(blocked[key], graph[key])


def test_default_top20_excludes_self_and_sums_to_one():
    metadata, p = profiles(23)
    users = np.array([f"u{i:02}" for i in range(23)])
    graph, _ = build_graph(users, p, metadata)
    assert graph["indices"].shape == (23, 20)
    assert users[graph["indices"][22]].tolist() == users[:20].tolist()
    assert np.all(graph["indices"] != np.arange(23)[:, None])
    np.testing.assert_allclose(graph["weights"], 1 / 20)


def test_zero_affinity_creates_no_edges():
    metadata, p = profiles(2)
    p[1, :, 0] = 0
    p[1, :, 4] = 1
    graph, _ = build_graph(["a", "b"], p, metadata)
    assert np.all(graph["weights"] == 0)


def test_shuffle_moves_whole_profiles_and_is_reproducible():
    metadata, p = profiles(5)
    p[:] = 0
    for row in range(5):
        p[row, :, row] = 1
    users = np.array(list("abcde"))
    shuffled, _ = build_graph(users, p, metadata, k=4, shuffle_seed=11)
    repeated, _ = build_graph(users, p, metadata, k=4, shuffle_seed=11)
    expected, _ = build_graph(users, p[shuffled["profile_permutation"]], metadata, k=4)
    for key in ("indices", "weights"):
        np.testing.assert_array_equal(shuffled[key], expected[key])
        np.testing.assert_array_equal(shuffled[key], repeated[key])
    assert not np.array_equal(shuffled["profile_permutation"], np.arange(5))
    np.testing.assert_array_equal(shuffled["users"], users)


@pytest.mark.parametrize("seed", [None, 11])
def test_absent_profiles_have_no_edges_in_either_direction(seed):
    metadata, p = profiles(5)
    p[1] = 0
    users = np.array(list("abcde"))
    affinity, _ = affinity_blocks(p, metadata, 0, 5)
    assert np.all(affinity[1] == 0)
    assert np.all(affinity[:, 1] == 0)
    graph, diagnostics = build_graph(users, p, metadata, k=4, shuffle_seed=seed)
    absent_row = int(np.flatnonzero(graph["profile_permutation"] == 1)[0])
    assert np.all(graph["weights"][absent_row] == 0)
    assert not np.any((graph["indices"] == absent_row) & (graph["weights"] > 0))
    assert diagnostics["absent_profile_users"] == [users[absent_row]]
    indices, weights = align_graph(graph, ["[PAD]", *users])
    assert np.all(weights[absent_row + 1] == 0)
    assert not np.any((indices == absent_row + 1) & (weights > 0))


def test_partial_feature_absence_is_rejected():
    metadata, p = profiles(2)
    p[1, 0] = 0
    with pytest.raises(ValueError, match="all 18"):
        build_graph(["a", "b"], p, metadata)


@pytest.mark.parametrize("tokens", [[], ["a", "b"], ["[PAD]", "a", "a", "b"]])
def test_alignment_rejects_invalid_tokens(tokens):
    metadata, p = profiles(2)
    graph, _ = build_graph(["a", "b"], p, metadata)
    with pytest.raises(ValueError, match="tokens differ"):
        align_graph(graph, tokens)
