"""Profile neighbour graph of one stage, built from stage-train rows only."""

import hashlib
from pathlib import Path

import numpy as np

from recsysup.core import Graph, SpecError, StageData, canonical_json, stable_hash
from recsysup.profiles.features import feature_profiles, load_table
from recsysup.profiles.text import (
    TEXT_ENCODERS,
    cache_path,
    default_encoder,
    text_profiles,
)

BLOCK = 256


def similarity_block(profiles, rows: slice, layout, profile: dict) -> np.ndarray:
    """Similarities [rows, n]: cosine, or the equal-weight mean of per-feature ones.

    Score: 1 - W1 / (L - 1), W1 from the CDFs. Choice: Bhattacharyya
    coefficient over known options (no renormalization); with the unknown gate,
    0 when unknown is an argmax (ties included) for either user.
    """
    if profile["similarity"] == "cosine":
        norms = np.linalg.norm(profiles, axis=1, keepdims=True)
        vectors = profiles / np.maximum(norms, 1e-12)
        return vectors[rows] @ vectors.T
    gate = profile["aggregation"].get("choice", {}).get("unknown_gate", False)
    total = 0.0
    for kind, start, size, unknown in layout:
        p = profiles[:, start : start + size]
        a = p[rows]
        if kind == "score":
            ca, cb = np.cumsum(a, axis=1), np.cumsum(p, axis=1)
            sim = np.ones((len(a), len(p)))
            for level in range(size - 1):
                sim -= np.abs(ca[:, level, None] - cb[None, :, level]) / (size - 1)
        else:
            keep = np.arange(size) != unknown
            sim = np.sqrt(a[:, keep]) @ np.sqrt(p[:, keep]).T
            if gate and unknown >= 0:
                known_a = a[:, unknown] < a.max(axis=1)
                known_b = p[:, unknown] < p.max(axis=1)
                sim = sim * (known_a[:, None] & known_b[None, :])
        total = total + sim
    return total / len(layout)


def _transform_profiles(
    profiles: np.ndarray, evidence: np.ndarray, mode: str
) -> np.ndarray:
    """Optional mean-centering or All-but-the-Top (top-3 PC removal) on evidenced rows."""
    if mode == "none" or not evidence.any():
        return profiles
    x = profiles[evidence].astype(np.float64)
    if mode == "center":
        x = x - x.mean(axis=0, keepdims=True)
    elif mode == "abtt3":
        xc = x - x.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(xc.T @ xc, full_matrices=False)
        pcs = vt[: min(3, vt.shape[0])]
        x = xc - (xc @ pcs.T) @ pcs
    else:
        raise ValueError(f"unknown graph transform {mode!r}")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.maximum(norms, 1e-12)
    out = np.zeros_like(profiles, dtype=np.float64)
    out[evidence] = x
    return out


def neighbours(profiles, evidence, layout, profile: dict, *, degrees=None):
    """Top-k / thresholded positive-similarity neighbours; ties by ascending position."""
    k, threshold = profile["graph"]["k"], profile["graph"]["min_similarity"]
    transform = profile["graph"].get("transform", "none")
    use_csls = profile["graph"].get("csls", False)
    weighting = profile["graph"]["weighting"]
    if weighting == "idf_similarity":
        if degrees is None:
            raise ValueError("weighting='idf_similarity' requires stage-train degrees")
        deg_arr = np.asarray(degrees, dtype=np.float64)
        if deg_arr.shape != (len(profiles),) or (deg_arr[evidence] < 1).any():
            raise ValueError("degrees must be >= 1 for evidenced users")
    profiles = _transform_profiles(profiles, evidence, transform)
    n = len(profiles)
    rk = None
    if use_csls:
        k_csls = k if k is not None else 20
        rk = np.zeros(n, dtype=np.float64)
        for start in range(0, n, BLOCK):
            block = similarity_block(
                profiles, slice(start, start + BLOCK), layout, profile
            )
            for offset, row in enumerate(block):
                anchor = start + offset
                if not evidence[anchor]:
                    continue
                row[anchor] = 0
                row[~evidence] = 0
                pos = row[row > 0]
                if len(pos) > k_csls:
                    pos = np.partition(pos, -k_csls)[-k_csls:]
                rk[anchor] = float(pos.mean()) if len(pos) else 0.0
    chosen: list[tuple[np.ndarray, np.ndarray]] = []
    for start in range(0, n, BLOCK):
        block = similarity_block(profiles, slice(start, start + BLOCK), layout, profile)
        for offset, row in enumerate(block):
            anchor = start + offset
            row[anchor] = 0
            row[~evidence] = 0
            ok = (row > 0) & (row >= threshold if threshold is not None else True)
            candidates = np.flatnonzero(ok) if evidence[anchor] else np.array([], int)
            score = (2.0 * row - rk[anchor] - rk) if use_csls else row
            if k is not None and len(candidates) > k:
                cut = np.partition(score[candidates], -k)[-k]
                candidates = candidates[score[candidates] >= cut]
            order = candidates[np.lexsort((candidates, -score[candidates]))][:k]
            chosen.append((order, row[order]))
    width = k if k is not None else max([1, *(len(c) for c, _ in chosen)])
    indices = np.zeros((n, width), dtype=np.int64)
    weights = np.zeros((n, width), dtype=np.float32)
    for anchor, (order, sims) in enumerate(chosen):
        if len(order):
            indices[anchor, : len(order)] = order
            if weighting == "uniform":
                weights[anchor, : len(order)] = 1 / len(order)
            elif weighting == "idf_similarity":
                raw_w = sims / np.log1p(deg_arr[order])
                weights[anchor, : len(order)] = raw_w / raw_w.sum()
            else:
                weights[anchor, : len(order)] = sims / sims.sum()
    return indices, weights


def shuffle_sources(evidence: np.ndarray, seed: int) -> np.ndarray:
    """Row -> source row of its profile: a seeded permutation among users with evidence."""
    source = np.arange(len(evidence))
    profiled = np.flatnonzero(evidence)
    source[profiled] = np.random.default_rng(seed).permutation(profiled)
    return source


def future_leakage(graph: Graph, stage: StageData, latest: np.ndarray) -> dict:
    """Share of edges (and of weight) whose neighbour profile uses a review written
    at or after the anchor user's (earliest) target time. Timestamps have day
    resolution, so a review of the same day counts as leaking. Anchors without
    a target are skipped.

    ``latest[row]`` is the latest time of the reviews that formed the profile at
    graph row ``row`` (after a shuffle: of the profile placed there).
    """
    target: dict[str, int] = {}
    for r in stage.targets:
        target[r.user] = min(target.get(r.user, r.time), r.time)
    edges = leaked = weight = leaked_weight = 0.0
    for anchor, token in enumerate(graph.user_tokens):
        mask = graph.weights[anchor] > 0
        if not mask.any() or str(token) not in target:
            continue
        leak = latest[graph.indices[anchor, mask]] >= target[str(token)]
        w = graph.weights[anchor, mask].astype(np.float64)
        edges += mask.sum()
        leaked += leak.sum()
        weight += w.sum()
        leaked_weight += w[leak].sum()
    return {
        "edges": float(leaked / edges) if edges else 0.0,
        "weight": float(leaked_weight / weight) if weight else 0.0,
    }


def input_identity(profile: dict, entry) -> dict:
    """What a profile reads besides the split: the encoder or a pinned feature table."""
    if profile["source"] in TEXT_ENCODERS:
        return dict(TEXT_ENCODERS[profile["source"]])
    name = profile["table"]
    if name not in entry.feature_tables:
        raise SpecError(f"dataset {entry.name} has no feature table {name!r}")
    return {"table": name, "table_sha256": entry.feature_tables[name]}


def build_graph(
    profile: dict,
    stage: StageData,
    entry,
    *,
    seed: int,
    cache_dir: Path,
    device: str = "cpu",
    texts=None,
    encoder=None,
    root: Path | None = None,
) -> Graph:
    """Graph of a canonical profile (``parse_profile``) over the stage-train users.

    With ``profile["shuffle"]`` the profiles are permuted among users with
    evidence by ``seed`` (the run's training seed) before neighbour selection.

    Injectable for tests and wiring: ``texts(entry, review_ids) -> {id: text}``
    (default ``datasets.raw_texts``), ``encoder(list[str]) -> array`` (default
    frozen MiniLM), ``root`` (default ``datasets.data_root()``).
    """
    rows = stage.train
    users = sorted({r.user for r in rows})
    if profile["source"] in TEXT_ENCODERS:
        if texts is None:
            from recsysup.datasets import raw_texts as texts
        review_texts = texts(entry, {r.review_id for r in rows})
        src = profile["source"]
        built = text_profiles(
            profile,
            rows,
            users,
            review_texts,
            path=cache_path(cache_dir, stage.manifest_sha256, device, source=src),
            encode=encoder or default_encoder(device, source=src),
        )
    else:
        if root is None:
            from recsysup.datasets import data_root

            root = data_root()
        identity = input_identity(profile, entry)
        path = Path(root) / entry.directory / "features" / f"{identity['table']}.npz"
        table = load_table(path, identity["table_sha256"])
        built = feature_profiles(profile, rows, users, table)
    # Builders see only stage.train; the held-out mutation tests guard that.
    profiles, layout, inputs = built
    position = {user: i for i, user in enumerate(users)}
    evidence = np.zeros(len(users), dtype=bool)
    latest = np.full(len(users), -np.inf)
    degrees = np.zeros(len(users), dtype=np.int64)
    for r in rows:
        degrees[position[r.user]] += 1
        if r.review_id in inputs:
            evidence[position[r.user]] = True
            latest[position[r.user]] = max(latest[position[r.user]], r.time)
    if np.any(profiles[~evidence] != 0):
        raise RuntimeError("users without evidence must have zero profiles")
    if profile["shuffle"]:
        source = shuffle_sources(evidence, seed)
        profiles, latest = profiles[source], latest[source]
    indices, weights = neighbours(profiles, evidence, layout, profile, degrees=degrees)
    tokens = np.array(users, dtype=str)
    graph = Graph(tokens, indices, weights, {})
    edges = int((weights > 0).sum())
    digest = hashlib.sha256(canonical_json(users).encode())
    digest.update(indices.tobytes() + weights.tobytes())
    info = {
        "spec_hash": stable_hash(profile),
        "input_hash": stable_hash(
            sorted(
                [r.review_id, r.user, inputs[r.review_id]]
                for r in rows
                if r.review_id in inputs
            )
        ),
        "graph_hash": digest.hexdigest(),
        "source": input_identity(profile, entry),
        "shuffle_seed": seed if profile["shuffle"] else None,
        "stats": {
            "users": len(users),
            "users_with_evidence": int(evidence.sum()),
            "users_with_edges": int((weights > 0).any(axis=1).sum()),
            "contributing_reviews": len(inputs),
            "edges": edges,
            "mean_degree": edges / max(len(users), 1),
        },
        "future_leakage": future_leakage(graph, stage, latest),
    }
    return Graph(tokens, indices, weights, info)
