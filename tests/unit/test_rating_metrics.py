import math

import numpy as np
import pytest

from recsysup.evaluation.rating import mae, rmse


def test_hand_computed_values() -> None:
    # Errors are [1, 0, -2, 0.5]: squared sum 5.25, absolute sum 3.5, n = 4.
    y_true = [1, 2, 3, 4]
    y_pred = [2.0, 2.0, 1.0, 4.5]
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(5.25 / 4))
    assert mae(y_true, y_pred) == pytest.approx(3.5 / 4)


def test_perfect_predictions_give_zero() -> None:
    ratings = np.array([1.0, 3.0, 5.0])
    assert rmse(ratings, ratings) == 0.0
    assert mae(ratings, ratings) == 0.0


def test_single_pair() -> None:
    assert rmse([4], [1]) == pytest.approx(3.0)
    assert mae([4], [1]) == pytest.approx(3.0)


def test_predictions_outside_rating_scale_are_not_clipped() -> None:
    # Clipping to a 1-5 scale would give 0 error for both pairs.
    assert rmse([5, 1], [6.5, -0.5]) == pytest.approx(1.5)
    assert mae([5, 1], [6.5, -0.5]) == pytest.approx(1.5)


def test_metrics_average_over_all_pairs() -> None:
    # Errors [3, 0, 0, 0]: RMSE = sqrt(9/4) = 1.5, MAE = 3/4.
    assert rmse([1, 1, 1, 1], [4, 1, 1, 1]) == pytest.approx(1.5)
    assert mae([1, 1, 1, 1], [4, 1, 1, 1]) == pytest.approx(0.75)


def test_large_integers_do_not_overflow() -> None:
    big = np.iinfo(np.int64).max
    y_true = np.array([big], dtype=np.int64)
    y_pred = np.array([-big], dtype=np.int64)
    assert mae(y_true, y_pred) == pytest.approx(2.0 * big)
    assert rmse(y_true, y_pred) == pytest.approx(2.0 * big)


@pytest.mark.parametrize(
    ("metric", "y_pred"), [(rmse, [1e200]), (mae, [1.7e308]), (rmse, [1.7e308])]
)
def test_overflowing_result_is_rejected(metric, y_pred: list) -> None:
    with pytest.raises(ValueError, match="overflowed"):
        metric([-1.7e308], y_pred)


@pytest.mark.parametrize("metric", [rmse, mae])
def test_empty_input_is_rejected(metric) -> None:
    with pytest.raises(ValueError, match="empty"):
        metric([], [])


@pytest.mark.parametrize("metric", [rmse, mae])
def test_length_mismatch_is_rejected(metric) -> None:
    with pytest.raises(ValueError, match="same length"):
        metric([1, 2, 3], [1, 2])


@pytest.mark.parametrize("metric", [rmse, mae])
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_values_are_rejected(metric, bad: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        metric([1.0, 2.0], [1.0, bad])
    with pytest.raises(ValueError, match="non-finite"):
        metric([bad, 2.0], [1.0, 2.0])


@pytest.mark.parametrize("metric", [rmse, mae])
def test_multidimensional_input_is_rejected(metric) -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        metric([[1, 2]], [[1, 2]])
    with pytest.raises(ValueError, match="one-dimensional"):
        metric(3.0, 3.0)


@pytest.mark.parametrize("metric", [rmse, mae])
@pytest.mark.parametrize("bad", [[True, False], ["1", "2"]])
def test_non_numeric_input_is_rejected(metric, bad: list) -> None:
    with pytest.raises(TypeError, match="real numbers"):
        metric(bad, [1.0, 2.0])
