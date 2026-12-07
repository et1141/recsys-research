"""Pure aggregation functions: window -> review -> (unit) -> user.

NOUL user aggregators take ``s`` [n, F], the values of a user's n usable
reviews (or units), and return [F]. With c_f = sum_i 1[s_if >= tau]:
mean sum s / n; binary sum 1[s >= tau] / n; max max s; positive_mean
sum s 1[s >= tau] / c (0 if c = 0); thresholded_sum sum s 1[s >= tau];
count_softmax softmax_f(c_f / T) (0 if all c_f = 0); frequency_softmax
softmax_f(c_f / (n T)) (0 if n = 0). Score and choice distributions use the
mean at both levels.
"""

import numpy as np


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def mean(s):
    return s.mean(axis=0)


def binary(s, tau):
    return (s >= tau).mean(axis=0)


def maximum(s):
    return s.max(axis=0)


def positive_mean(s, tau):
    c = (s >= tau).sum(axis=0)
    total = (s * (s >= tau)).sum(axis=0)
    return np.divide(total, c, out=np.zeros(s.shape[1]), where=c > 0)


def thresholded_sum(s, tau):
    return (s * (s >= tau)).sum(axis=0)


def count_softmax(s, tau, temperature):
    c = (s >= tau).sum(axis=0)
    return _softmax(c / temperature) if c.any() else np.zeros(s.shape[1])


def frequency_softmax(s, tau, temperature):
    if len(s) == 0:
        return np.zeros(s.shape[1])
    return _softmax((s >= tau).sum(axis=0) / (len(s) * temperature))


WINDOW_NOUL = {"max": maximum, "mean": mean}
USER_NOUL = {
    "mean": mean,
    "binary": binary,
    "max": maximum,
    "positive_mean": positive_mean,
    "thresholded_sum": thresholded_sum,
    "count_softmax": count_softmax,
    "frequency_softmax": frequency_softmax,
}


def unit_means(values: np.ndarray, units: list) -> np.ndarray:
    """Average rows with the same unit key; units keep first-appearance order."""
    groups: dict = {}
    for i, key in enumerate(units):
        groups.setdefault(key, []).append(i)
    return np.stack([values[rows].mean(axis=0) for rows in groups.values()])
