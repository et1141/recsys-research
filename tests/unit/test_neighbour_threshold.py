"""Analytical checks for filtering saved candidates by unnormalized cosine."""

import numpy as np
import pytest

from recsysup.data.neighbour_threshold import threshold_neighbours


def test_raw_cosine_boundary_and_survivor_weight_normalization():
    profiles = np.array(
        [
            [0, 0],
            [1, 0],
            [0.7, np.sqrt(0.51)],
            [0.8, 0.6],
            [0.699, np.sqrt(1 - 0.699**2)],
            [0, 0],
        ]
    )
    indices = np.zeros((6, 20), dtype=np.int64)
    weights = np.zeros((6, 20), dtype=np.float32)
    indices[1, :3] = [2, 3, 4]
    weights[1, :3] = [0.2, 0.3, 0.5]
    original = weights.copy()
    filtered_ids, filtered = threshold_neighbours(
        profiles, indices, weights, threshold=0.7
    )
    np.testing.assert_array_equal(filtered_ids, indices)
    # The .7 boundary survives although its saved normalized weight is only .2.
    np.testing.assert_allclose(filtered[1, :3], [0.4, 0.6, 0])
    np.testing.assert_array_equal(filtered[[0, 2, 3, 4, 5]], 0)
    np.testing.assert_array_equal(weights, original)


def test_empty_rows_self_padding_missing_and_no_replacement():
    profiles = np.array([[0, 0], [1, 0], [0.6, 0.8], [0, 0], [1, 0]])
    indices = np.zeros((5, 20), dtype=np.int64)
    weights = np.zeros((5, 20), dtype=np.float32)
    indices[1, :4] = [2, 1, 0, 3]
    weights[1, :4] = 0.25
    ids, filtered = threshold_neighbours(profiles, indices, weights, threshold=0.7)
    np.testing.assert_array_equal(filtered, 0)
    np.testing.assert_array_equal(ids, indices)
    # User 4 would have cosine 1, but is not an existing candidate.
    assert 4 not in ids[1]
    assert ids.shape[1] == 20


def test_float64_cosine_normalizes_nonunit_cached_profiles():
    profiles = np.array([[0, 0], [10, 0], [8, 6]], dtype=np.float32)
    indices = np.array([[0], [2], [1]])
    weights = np.array([[0], [1], [1]], dtype=np.float32)
    _, filtered = threshold_neighbours(profiles, indices, weights, threshold=0.9)
    np.testing.assert_array_equal(filtered, 0)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        threshold_neighbours(
            np.zeros((1, 2)),
            np.zeros((1, 20), int),
            np.zeros((1, 20)),
            threshold=threshold,
        )
