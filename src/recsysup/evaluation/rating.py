"""Rating-prediction metrics.

All experiments use these functions so that their metrics stay comparable.
Each metric is a global average over all (true rating, prediction) pairs.
Predictions are used as given: they are never clipped to the rating scale.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error: sqrt(mean((y_pred - y_true) ** 2))."""
    errors = _errors(y_true, y_pred)
    with np.errstate(over="ignore"):
        value = float(np.sqrt(np.mean(np.square(errors))))
    return _finite_result(value, "rmse")


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error: mean(|y_pred - y_true|)."""
    errors = _errors(y_true, y_pred)
    with np.errstate(over="ignore"):
        value = float(np.mean(np.abs(errors)))
    return _finite_result(value, "mae")


def _finite_result(value: float, name: str) -> float:
    if not np.isfinite(value):
        raise ValueError(f"{name} overflowed: errors are too large to aggregate")
    return value


def _errors(y_true: ArrayLike, y_pred: ArrayLike) -> NDArray[np.float64]:
    true = _as_ratings(y_true, "y_true")
    pred = _as_ratings(y_pred, "y_pred")
    if true.shape != pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length, got {true.size} and "
            f"{pred.size}"
        )
    with np.errstate(over="ignore"):
        return pred - true


def _as_ratings(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(values)
    if array.dtype == np.bool_ or not (
        np.issubdtype(array.dtype, np.integer)
        or np.issubdtype(array.dtype, np.floating)
    ):
        raise TypeError(f"{name} must contain real numbers, got dtype {array.dtype}")
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    array = array.astype(np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values (NaN or infinity)")
    return array
