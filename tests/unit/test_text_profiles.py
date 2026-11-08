import gzip
import json

import numpy as np

from recsysup.data.text_profiles import (
    aggregate_profiles,
    cosine_neighbours,
    training_texts,
)


def test_profiles_normalize_reviews_before_user_average():
    # Unit vectors (1,0) and (0,1) must contribute equally despite raw magnitude.
    vectors = {"first": [10, 0], "second": [0, 1]}
    profiles, counts = aggregate_profiles(
        [("a", "first"), ("a", "second")],
        ["PAD", "a", "empty"],
        lambda texts: np.array([vectors[t] for t in texts]),
        batch_size=1,
    )
    np.testing.assert_allclose(profiles[1], [2**-0.5, 2**-0.5], rtol=1e-6)
    np.testing.assert_equal(counts, [0, 2, 0])
    np.testing.assert_equal(profiles[[0, 2]], 0)


def test_graph_positive_nonself_ties_and_missing_profiles():
    profiles = np.array([[0, 0], [1, 0], [1, 0], [1, 0], [-1, 0]], dtype=np.float32)
    ids, weights = cosine_neighbours(profiles, k=1, block_size=2)
    assert ids[1, 0] == 2
    assert ids[2, 0] == 1
    assert ids[3, 0] == 1
    np.testing.assert_equal(weights[:, 0], [0, 1, 1, 1, 0])


def test_training_texts_excludes_heldout_and_uses_latest_pair(tmp_path):
    path = tmp_path / "reviews.json.gz"
    records = [
        ("a", "x", 1, "old"),
        ("a", "x", 2, "training"),
        ("a", "y", 3, "SECRET HELDOUT"),
        ("b", "x", 1, ""),
    ]
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for user, item, time, text in records:
            stream.write(
                json.dumps(
                    {
                        "reviewerID": user,
                        "asin": item,
                        "unixReviewTime": time,
                        "reviewText": text,
                    }
                )
                + "\n"
            )
    assert training_texts(path, {("a", "x"), ("b", "x")}) == [("a", "training")]
