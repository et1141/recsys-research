"""Filter fixed neighbour candidates by cosine of aligned cached profiles."""

import math

import numpy as np


def threshold_neighbours(profiles, indices, weights, *, threshold: float):
    """Keep existing positive edges with raw cosine >= threshold, then normalize.

    Candidate IDs/order are immutable. Cosines use float64 normalized profiles;
    saved row-normalized weights are only used for the surviving weighted mean.
    No replacement neighbours are introduced when an edge is removed.
    """
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("profile threshold must be finite and in [0, 1]")
    vectors = np.asarray(profiles, dtype=np.float64)
    indices, weights = np.asarray(indices), np.asarray(weights)
    if (
        vectors.ndim != 2
        or not np.isfinite(vectors).all()
        or indices.ndim != 2
        or indices.shape != weights.shape
        or len(indices) != len(vectors)
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(indices < 0)
        or np.any(indices >= len(vectors))
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
    ):
        raise ValueError("invalid threshold graph inputs")
    norms = np.linalg.norm(vectors, axis=1)
    vectors = np.divide(
        vectors, norms[:, None], out=np.zeros_like(vectors), where=norms[:, None] > 0
    )
    # Work one candidate column at a time: O(users * dimensions) memory,
    # independent of the total candidate count.
    retained = np.zeros(weights.shape, dtype=np.float64)
    for column in range(indices.shape[1]):
        targets = indices[:, column]
        cosine = np.einsum("ij,ij->i", vectors, vectors[targets])
        eligible = (
            (weights[:, column] > 0)
            & (cosine >= threshold)
            & (norms > 0)
            & (norms[targets] > 0)
            & (targets != np.arange(len(vectors)))
            & (targets != 0)
        )
        eligible[0] = False
        retained[eligible, column] = weights[eligible, column]
    sums = retained.sum(axis=1, keepdims=True)
    np.divide(retained, sums, out=retained, where=sums > 0)
    return indices.copy(), retained.astype(np.float32)
