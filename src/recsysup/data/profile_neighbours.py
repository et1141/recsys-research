"""Model-independent, exact profile graphs and compact versioned artifacts.

Selection uses FP64 normalized raw cosine; saved weights are FP32. Historical
FP32 top-K caches remain separate and can differ at rounding boundaries.
"""

import argparse
import hashlib
import json
from numbers import Integral, Real
from pathlib import Path

import numpy as np

BUILDER_VERSION = "profile-csr-v1"
NUMERICAL_RECIPE = {
    "format": BUILDER_VERSION,
    "cosine_precision": "float64",
    "weight_precision": "float32",
    "threshold_comparison": "raw_cosine>=threshold and raw_cosine>0",
}


def validate_options(selection, k, threshold, weighting):
    """One selection/weighting contract for construction and artifact I/O."""
    if not isinstance(selection, str) or selection not in {
        "topk",
        "threshold",
        "topk_threshold",
    }:
        raise ValueError("unknown selection")
    if not isinstance(weighting, str) or weighting not in {"cosine", "uniform"}:
        raise ValueError("unknown weighting")
    if selection == "threshold":
        if k is not None:
            raise ValueError("threshold requires k=None")
    elif isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
        raise ValueError("topk requires positive integer k")
    if selection == "topk":
        if threshold is not None:
            raise ValueError("topk requires threshold=None")
    else:
        if isinstance(threshold, bool) or not isinstance(threshold, Real):
            raise ValueError("threshold must be finite in [0, 1]")
        numeric_threshold = float(threshold)
        if not np.isfinite(numeric_threshold) or not 0 <= numeric_threshold <= 1:
            raise ValueError("threshold must be finite in [0, 1]")


def validate_csr(indptr, indices, weights, n_users):
    """Reject malformed graphs, including duplicate and zero-weight edges."""
    indptr, indices, weights = map(np.asarray, (indptr, indices, weights))
    if (
        n_users < 1
        or indptr.shape != (n_users + 1,)
        or indices.ndim != 1
        or weights.shape != indices.shape
        or not np.issubdtype(indptr.dtype, np.integer)
        or not np.issubdtype(indices.dtype, np.integer)
        or indptr[0] != 0
        or indptr[-1] != len(indices)
        or np.any(indptr < 0)
        or np.any(indptr > len(indices))
        or np.any(indptr[1:] < indptr[:-1])
        or np.any(indices <= 0)
        or np.any(indices >= n_users)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
        or indptr[1] != 0
    ):
        raise ValueError("invalid CSR neighbours")
    weights = weights.astype(np.float32)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("CSR weights must remain positive finite FP32 values")
    for user in range(n_users):
        start, end = indptr[user : user + 2]
        row = indices[start:end]
        if len(row) and (
            user in row
            or len(np.unique(row)) != len(row)
            or not np.isclose(weights[start:end].sum(), 1)
        ):
            raise ValueError(
                "CSR rows require distinct nonself neighbours and unit sums"
            )
    return indptr.astype(np.int64), indices.astype(np.int64), weights.astype(np.float32)


def build_neighbours(
    profiles,
    *,
    selection="topk",
    k=20,
    threshold=None,
    weighting="cosine",
    block_size=256,
):
    """Return CSR (indptr, indices, weights), ordered by cosine then user ID.

    Threshold searches every eligible user with no degree cap. Temporary cosine
    storage is block_size * n_users; neither graph nor loss pads variable degrees.
    Zero vectors are missing profiles. Row zero is always RecBole padding.
    """
    validate_options(selection, k, threshold, weighting)
    vectors = np.asarray(profiles, dtype=np.float64)
    if (
        vectors.ndim != 2
        or min(vectors.shape) < 1
        or not np.isfinite(vectors).all()
        or isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size < 1
    ):
        raise ValueError("invalid profile graph inputs")
    # Scale before normalization to avoid overflow for finite large inputs.
    scale = np.max(np.abs(vectors), axis=1, keepdims=True)
    vectors = np.divide(vectors, scale, out=np.zeros_like(vectors), where=scale > 0)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, norms, out=vectors, where=norms > 0)
    vectors[0] = 0
    pointers, targets, values = [0], [], []
    for start in range(0, len(vectors), block_size):
        scores = vectors[start : start + block_size] @ vectors.T
        for offset, row in enumerate(scores):
            user = start + offset
            row[user] = 0
            eligible = np.flatnonzero(
                (row > 0) & (True if threshold is None else row >= threshold)
            )
            chosen = eligible[np.lexsort((eligible, -row[eligible]))]
            if k is not None:
                chosen = chosen[:k]
            weights = row[chosen] if weighting == "cosine" else np.ones(len(chosen))
            if len(chosen):
                weights = weights / weights.sum()
            targets.append(chosen)
            values.append(weights)
            pointers.append(pointers[-1] + len(chosen))
    return validate_csr(
        np.array(pointers),
        np.concatenate(targets),
        np.concatenate(values),
        len(vectors),
    )


def graph_statistics(indptr, indices, weights):
    degrees = np.diff(indptr)[1:]
    return {
        "edges": len(indices),
        "users": len(degrees),
        "covered_users": int(np.count_nonzero(degrees)),
        "isolated_users": int(np.count_nonzero(degrees == 0)),
        "degree_quantiles": np.quantile(degrees, [0, 0.25, 0.5, 0.75, 1]).tolist()
        if len(degrees)
        else [0] * 5,
        "csr_bytes": indptr.nbytes + indices.nbytes + weights.nbytes,
    }


def validate_metadata(metadata, graph):
    """Validate a complete portable recipe; source paths need not exist here."""
    if not isinstance(metadata, dict):
        raise TypeError("compact graph metadata must be a mapping")
    fields = (
        "selection",
        "k",
        "threshold",
        "weighting",
        "profile_source",
        "profile_source_sha256",
    )
    if any(field not in metadata for field in fields):
        raise ValueError(
            "compact graph metadata requires complete recipe and source identity"
        )
    validate_options(
        metadata["selection"],
        metadata["k"],
        metadata["threshold"],
        metadata["weighting"],
    )
    if any(metadata.get(key) != value for key, value in NUMERICAL_RECIPE.items()):
        raise ValueError("unsupported compact graph format or numerical recipe")
    if (
        not isinstance(metadata["profile_source"], str)
        or not metadata["profile_source"].strip()
    ):
        raise ValueError("profile_source must be a nonempty source identifier")
    source_hash = metadata["profile_source_sha256"]
    if (
        not isinstance(source_hash, str)
        or len(source_hash) != 64
        or any(c not in "0123456789abcdefABCDEF" for c in source_hash)
    ):
        raise ValueError("profile_source_sha256 must identify the source artifact")
    if "block_size" in metadata and (
        isinstance(metadata["block_size"], bool)
        or not isinstance(metadata["block_size"], Integral)
        or metadata["block_size"] < 1
    ):
        raise ValueError("block_size must be a positive integer")
    indptr, indices, weights = graph
    if metadata["k"] is not None and np.any(np.diff(indptr) > metadata["k"]):
        raise ValueError("graph degree exceeds recipe k")
    expected = graph_statistics(indptr, indices, weights)
    try:
        recorded = json.dumps(
            metadata.get("statistics"), sort_keys=True, allow_nan=False
        )
    except (TypeError, ValueError) as error:
        raise ValueError("invalid graph statistics") from error
    if recorded != json.dumps(expected, sort_keys=True):
        raise ValueError("graph statistics differ from stored arrays")
    return metadata


def save_graph(path, graph, user_tokens, metadata):
    """Save a new artifact; never overwrite a historical graph."""
    tokens = np.asarray(user_tokens).astype(str)
    if tokens.ndim != 1 or len(np.unique(tokens)) != len(tokens):
        raise ValueError("user_tokens must be a unique one-dimensional mapping")
    indptr, indices, weights = graph
    indptr, indices, weights = validate_csr(indptr, indices, weights, len(tokens))
    if not isinstance(metadata, dict):
        raise TypeError("compact graph metadata must be a mapping")
    metadata = {**NUMERICAL_RECIPE, **metadata}
    metadata.setdefault("statistics", graph_statistics(indptr, indices, weights))
    validate_metadata(metadata, (indptr, indices, weights))
    encoded_metadata = json.dumps(metadata, sort_keys=True, allow_nan=False)
    with Path(path).open("xb") as handle:
        np.savez_compressed(
            handle,
            indptr=indptr,
            indices=indices,
            weights=weights,
            user_tokens=tokens,
            metadata=encoded_metadata,
        )
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profiles", type=Path, help="Aligned profiles.npz, including user_tokens"
    )
    parser.add_argument("output", type=Path, help="New compact graph NPZ")
    parser.add_argument(
        "--selection", choices=["topk", "threshold", "topk_threshold"], default="topk"
    )
    parser.add_argument("--k", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--weighting", choices=["cosine", "uniform"], default="cosine")
    parser.add_argument("--block-size", type=int, default=256)
    args = parser.parse_args(argv)
    options = {
        "selection": args.selection,
        "k": (
            args.k
            if args.k is not None
            else (None if args.selection == "threshold" else 20)
        ),
        "threshold": args.threshold,
        "weighting": args.weighting,
        "block_size": args.block_size,
    }
    with np.load(args.profiles, allow_pickle=False) as source:
        graph = build_neighbours(source["profiles"], **options)
        metadata = save_graph(
            args.output,
            graph,
            source["user_tokens"],
            {
                **options,
                "profile_source": str(args.profiles.resolve()),
                "profile_source_sha256": hashlib.sha256(
                    args.profiles.read_bytes()
                ).hexdigest(),
            },
        )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
