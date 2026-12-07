import numpy as np
import pytest

from recsysup.core import Graph


def graph():
    # a -> b (0.75), a -> c (0.25); b -> a; c has no edges (padding row).
    return Graph(
        np.array(["a", "b", "c"]),
        np.array([[1, 2], [0, 0], [0, 0]]),
        np.array([[0.75, 0.25], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        {},
    )


def test_aligned_maps_rows_and_neighbours_to_model_ids():
    indices, weights = graph().aligned(np.array(["[PAD]", "c", "a", "b"]))
    assert indices.tolist() == [[0, 0], [0, 0], [3, 1], [2, 0]]
    np.testing.assert_allclose(weights, [[0, 0], [0, 0], [0.75, 0.25], [1, 0]])


@pytest.mark.parametrize(
    "tokens", [["[PAD]", "a", "b"], ["[PAD]", "a", "b", "c", "d"], ["a", "b", "c"]]
)
def test_aligned_requires_the_same_users(tokens):
    with pytest.raises(ValueError, match="differ|PAD"):
        graph().aligned(np.array(tokens))
