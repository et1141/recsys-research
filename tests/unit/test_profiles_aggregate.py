"""Hand-computed checks of the profile aggregation formulas."""

import math

import numpy as np
import pytest

from recsysup.profiles.aggregate import USER_NOUL, WINDOW_NOUL, unit_means

# Three reviews x two features; tau = 0.5 gives c = [2, 1], n = 3.
S = np.array([[0.2, 0.9], [0.6, 0.4], [0.8, 0.1]])


def softmax(values):
    e = [math.exp(v) for v in values]
    return [v / sum(e) for v in e]


@pytest.mark.parametrize(
    ("name", "params", "expected"),
    [
        ("mean", {}, [1.6 / 3, 1.4 / 3]),
        ("binary", {"tau": 0.5}, [2 / 3, 1 / 3]),
        ("max", {}, [0.8, 0.9]),
        ("positive_mean", {"tau": 0.5}, [0.7, 0.9]),
        ("thresholded_sum", {"tau": 0.5}, [1.4, 0.9]),
        ("count_softmax", {"tau": 0.5, "temperature": 1.0}, softmax([2, 1])),
        ("count_softmax", {"tau": 0.5, "temperature": 2.0}, softmax([1, 0.5])),
        (
            "frequency_softmax",
            {"tau": 0.5, "temperature": 1.0},
            softmax([2 / 3, 1 / 3]),
        ),
        (
            "frequency_softmax",
            {"tau": 0.5, "temperature": 0.5},
            softmax([4 / 3, 2 / 3]),
        ),
    ],
)
def test_user_noul_formulas(name, params, expected):
    np.testing.assert_allclose(USER_NOUL[name](S, **params), expected, rtol=1e-12)


def test_threshold_is_inclusive_and_empty_counts_give_zero():
    s = np.array([[0.5, 0.1], [0.3, 0.2]])
    np.testing.assert_allclose(USER_NOUL["binary"](s, tau=0.5), [0.5, 0])
    np.testing.assert_allclose(USER_NOUL["positive_mean"](s, tau=0.5), [0.5, 0])
    low = np.array([[0.1, 0.2]])
    np.testing.assert_array_equal(
        USER_NOUL["count_softmax"](low, tau=0.5, temperature=1.0), [0, 0]
    )
    np.testing.assert_array_equal(
        USER_NOUL["frequency_softmax"](np.zeros((0, 2)), tau=0.5, temperature=1.0),
        [0, 0],
    )
    # n > 0 with no positive answer: softmax of zeros, as the formula states.
    np.testing.assert_allclose(
        USER_NOUL["frequency_softmax"](low, tau=0.5, temperature=1.0), [0.5, 0.5]
    )


def test_window_aggregators():
    windows = np.array([[0.2], [0.8]])
    assert WINDOW_NOUL["max"](windows).tolist() == [0.8]
    assert WINDOW_NOUL["mean"](windows).tolist() == [0.5]


def test_unit_means_average_within_unit_first():
    values = np.array([[1.0], [3.0], [10.0]])
    np.testing.assert_array_equal(unit_means(values, ["x", "x", "y"]), [[2.0], [10.0]])
    # Equal units, then equal reviews: (2 + 10) / 2 instead of 14 / 3.
    assert unit_means(values, ["x", "x", "y"]).mean() == 6.0
