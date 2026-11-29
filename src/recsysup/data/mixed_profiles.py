"""Exact directed top-k mixed-profile affinity graph, with token-stable ties."""

import numpy as np


def affinity_blocks(probabilities, metadata, start, stop):
    """Return the fixed mean over 18 features and each feature affinity sum.

    Scores use normalized ordinal CDF Wasserstein distance. Choices use the
    Bhattacharyya coefficient over known categories, without renormalization.
    An unknown maximum, including a tie, sets the choice affinity to zero.
    """
    p = probabilities
    total = np.zeros((stop - start, len(p)), dtype=np.float64)
    sums = np.zeros(18, dtype=np.float64)
    for f, feature in enumerate(metadata):
        size = len(feature["categories"])
        left, right = p[start:stop, f, :size], p[:, f, :size]
        if feature["type"] == "score":
            if feature["categories"] != ["0", "1", "2", "3", "4"]:
                raise ValueError("score categories must be ordered 0..4")
            lc, rc = np.cumsum(left, axis=1)[:, :4], np.cumsum(right, axis=1)[:, :4]
            value = np.ones(total.shape, dtype=np.float64)
            for category in range(4):
                value -= np.abs(lc[:, category, None] - rc[None, :, category]) / 4
        elif feature["type"] == "choice":
            unknown = feature["unknown_index"]
            keep = np.arange(size) != unknown
            value = np.sqrt(left[:, keep]) @ np.sqrt(right[:, keep]).T
            # Unknown tied for the maximum is also an unknown argmax.
            known_left = left[:, unknown] < left.max(axis=1)
            known_right = right[:, unknown] < right.max(axis=1)
            value *= known_left[:, None] & known_right[None, :]
        else:
            raise ValueError("unsupported feature type")
        # Zero distributions encode absent TRAIN evidence. In particular, two
        # zero ordinal CDFs must not appear maximally similar.
        value *= (left.sum(axis=1) > 0)[:, None] & (right.sum(axis=1) > 0)[None, :]
        value = np.clip(value, 0, 1)
        sums[f] = value.sum(dtype=np.float64)
        total += value / 18
    return total, sums


def build_graph(
    users, probabilities, metadata, *, k=20, block_size=256, shuffle_seed=None
):
    """Build directed top-k neighbours for complete or wholly absent profiles.

    Exact ties use user token order. A shuffle assigns whole profile rows to
    fixed user tokens before graph construction. Zero affinities create no edge.
    """
    users = np.asarray(users).astype(str)
    p = np.asarray(probabilities, dtype=np.float32)
    if len(metadata) != 18 or p.shape != (len(users), 18, 14):
        raise ValueError("expected n users x 18 features x 14 padded categories")
    if not len(users):
        raise ValueError("profiles must contain users")
    if len(set(users)) != len(users) or np.any(users == "[PAD]"):
        raise ValueError("user tokens must be unique, without padding")
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("invalid profile probabilities")
    feature_masses = np.zeros((len(users), 18), dtype=np.float64)
    for f, feature in enumerate(metadata):
        size = len(feature["categories"])
        if not 1 <= size <= 14:
            raise ValueError("category count must be within padded dimension")
        if feature["type"] == "choice" and not 0 <= feature["unknown_index"] < size:
            raise ValueError("categorical unknown index is outside categories")
        feature_masses[:, f] = p[:, f, :size].sum(1)
        if np.any(p[:, f, size:] != 0):
            raise ValueError("probability row has nonzero category padding")
    complete = np.all(np.isclose(feature_masses, 1, atol=1e-5), axis=1)
    absent = np.all(feature_masses == 0, axis=1)
    if not np.all(np.logical_or(complete, absent)):
        raise ValueError(
            "each user needs all 18 normalized distributions or all 18 absent"
        )
    if k <= 0 or block_size <= 0:
        raise ValueError("k and block_size must be positive")
    # permutation[row] gives the original profile assigned to this user's row.
    permutation = np.arange(len(users))
    if shuffle_seed is not None:
        permutation = np.random.default_rng(shuffle_seed).permutation(len(users))
    p = p[permutation]
    indices = np.zeros((len(users), k), dtype=np.int64)
    weights = np.zeros((len(users), k), dtype=np.float32)
    raw = np.zeros((len(users), k), dtype=np.float32)
    feature_sums = np.zeros(18)
    token_order = np.argsort(users, kind="stable")
    for start in range(0, len(users), block_size):
        stop = min(start + block_size, len(users))
        values, sums = affinity_blocks(p, metadata, start, stop)
        feature_sums += sums
        for local, row in enumerate(range(start, stop)):
            values[local, row] = 0
            # Stable descending sort retains token order for exact ties.
            chosen = token_order[
                np.argsort(-values[local, token_order], kind="stable")
            ][:k]
            chosen = chosen[values[local, chosen] > 0]
            n = len(chosen)
            indices[row, :n] = chosen
            raw[row, :n] = values[local, chosen]
            if n:
                weights[row, :n] = raw[row, :n] / raw[row, :n].sum(dtype=np.float64)
    diagnostics = {
        "feature_ids": [f["id"] for f in metadata],
        "feature_mean_affinity_including_self": (
            feature_sums / max(1, len(users) ** 2)
        ).tolist(),
        "degrees": (weights > 0).sum(1).tolist(),
        "row_weight_sums": weights.sum(1).tolist(),
        "selected_raw_affinity_mean": float(raw[raw > 0].mean())
        if np.any(raw > 0)
        else 0,
        "k": k,
        "shuffle_seed": shuffle_seed,
        "absent_profile_users": users[absent[permutation]].tolist(),
        "affinity": "fixed-mean-18 ordinal-W1 categorical-known-BC unknown-argmax-zero",
    }
    return {
        "users": users,
        "indices": indices,
        "weights": weights,
        "raw_affinity": raw,
        "profile_permutation": permutation,
    }, diagnostics


def align_graph(graph, user_tokens):
    """Map graph token rows and neighbours to a fresh RecBole map, including PAD."""
    tokens = list(map(str, user_tokens))
    graph_users = list(map(str, graph["users"]))
    if (
        not tokens
        or tokens[0] != "[PAD]"
        or len(tokens) != len(graph_users) + 1
        or len(set(tokens)) != len(tokens)
        or set(tokens[1:]) != set(graph_users)
    ):
        raise ValueError("graph and benchmark user tokens differ")
    mapping = {token: i for i, token in enumerate(tokens)}
    rows = np.array([mapping[u] for u in graph_users])
    indices = np.zeros((len(tokens), graph["indices"].shape[1]), dtype=np.int64)
    weights = np.zeros_like(indices, dtype=np.float32)
    indices[rows] = rows[graph["indices"]]
    weights[rows] = graph["weights"]
    return indices, weights
