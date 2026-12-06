"""Profile neighbour graph of one stage, built from stage-train rows only."""

import hashlib
from pathlib import Path

import numpy as np

from recsysup.core import Graph, StageData, canonical_json, stable_hash
from recsysup.data.text_profiles import ENCODER
from recsysup.profiles.features import feature_profiles, load_table
from recsysup.profiles.text import (
    ENCODER_REVISION,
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


def neighbours(profiles, evidence, layout, profile: dict):
    """Top-k / thresholded positive-similarity neighbours; ties by ascending position."""
    k, threshold = profile["graph"]["k"], profile["graph"]["min_similarity"]
    n = len(profiles)
    chosen: list[tuple[np.ndarray, np.ndarray]] = []
    for start in range(0, n, BLOCK):
        block = similarity_block(profiles, slice(start, start + BLOCK), layout, profile)
        for offset, row in enumerate(block):
            anchor = start + offset
            row[anchor] = 0
            row[~evidence] = 0
            ok = (row > 0) & (row >= threshold if threshold is not None else True)
            candidates = np.flatnonzero(ok) if evidence[anchor] else np.array([], int)
            if k is not None and len(candidates) > k:
                cut = np.partition(row[candidates], -k)[-k]
                candidates = candidates[row[candidates] >= cut]
            order = candidates[np.lexsort((candidates, -row[candidates]))][:k]
            chosen.append((order, row[order]))
    width = k if k is not None else max([1, *(len(c) for c, _ in chosen)])
    indices = np.zeros((n, width), dtype=np.int64)
    weights = np.zeros((n, width), dtype=np.float32)
    for anchor, (order, sims) in enumerate(chosen):
        if len(order):
            indices[anchor, : len(order)] = order
            uniform = profile["graph"]["weighting"] == "uniform"
            weights[anchor, : len(order)] = (
                1 / len(order) if uniform else sims / sims.sum()
            )
    return indices, weights


def shuffle_sources(evidence: np.ndarray, seed: int) -> np.ndarray:
    """Row -> source row of its profile: a seeded permutation among users with evidence."""
    source = np.arange(len(evidence))
    profiled = np.flatnonzero(evidence)
    source[profiled] = np.random.default_rng(seed).permutation(profiled)
    return source


def future_leakage(graph: Graph, stage: StageData, latest=None) -> dict:
    """Share of edges (and of weight) whose neighbour profile uses a review written
    after the anchor user's (earliest) target time. Anchors without a target are skipped.

    ``latest[row]`` is the latest time of the reviews that formed the profile at
    that row (``build_graph`` passes it exactly, shuffle included). Without it,
    all stage-train rows of the neighbour's token count (an upper bound).
    """
    if latest is None:
        last: dict[str, int] = {}
        for r in stage.train:
            last[r.user] = max(last.get(r.user, r.time), r.time)
        latest = np.array([last.get(str(t), -np.inf) for t in graph.user_tokens])
    target: dict[str, int] = {}
    for r in stage.targets:
        target[r.user] = min(target.get(r.user, r.time), r.time)
    edges = leaked = weight = leaked_weight = 0.0
    for anchor, token in enumerate(graph.user_tokens):
        mask = graph.weights[anchor] > 0
        if not mask.any() or str(token) not in target:
            continue
        leak = latest[graph.indices[anchor, mask]] > target[str(token)]
        w = graph.weights[anchor, mask].astype(np.float64)
        edges += mask.sum()
        leaked += leak.sum()
        weight += w.sum()
        leaked_weight += w[leak].sum()
    return {
        "edges": float(leaked / edges) if edges else 0.0,
        "weight": float(leaked_weight / weight) if weight else 0.0,
    }


def build_graph(
    profile: dict,
    stage: StageData,
    entry,
    *,
    cache_dir: Path,
    device: str = "cpu",
    texts=None,
    encoder=None,
    root: Path | None = None,
) -> Graph:
    """Graph of a canonical profile (``parse_profile``) over the stage-train users.

    Injectable for tests and wiring: ``texts(entry, review_ids) -> {id: text}``
    (default ``datasets.raw_texts``), ``encoder(list[str]) -> array`` (default
    frozen MiniLM), ``root`` (default ``datasets.data_root()``).
    """
    rows = stage.train
    users = sorted({r.user for r in rows})
    if profile["source"] == "minilm":
        if texts is None:
            from recsysup.datasets import raw_texts as texts
        review_texts = texts(entry, {r.review_id for r in rows})
        built = text_profiles(
            profile,
            rows,
            users,
            review_texts,
            path=cache_path(cache_dir, stage.manifest_sha256),
            encode=encoder or default_encoder(device),
        )
        identity = {"encoder": ENCODER, "encoder_revision": ENCODER_REVISION}
    else:
        if root is None:
            from recsysup.datasets import data_root

            root = data_root()
        name = profile["table"]
        if name not in entry.feature_tables:
            raise ValueError(f"dataset {entry.name} has no feature table {name}")
        sha = entry.feature_tables[name]
        table = load_table(
            Path(root) / entry.directory / "features" / f"{name}.npz", sha
        )
        built = feature_profiles(profile, rows, users, table)
        identity = {"table": name, "table_sha256": sha}
    profiles, layout, inputs, usable = built
    # Leakage guards: only stage-train reviews contribute, and all usable ones do.
    if not set(inputs) <= {r.review_id for r in rows} or set(inputs) != usable:
        raise RuntimeError("profile inputs differ from the usable stage-train reviews")
    position = {user: i for i, user in enumerate(users)}
    evidence = np.zeros(len(users), dtype=bool)
    latest = np.full(len(users), -np.inf)
    for r in rows:
        if r.review_id in inputs:
            evidence[position[r.user]] = True
            latest[position[r.user]] = max(latest[position[r.user]], r.time)
    if np.any(profiles[~evidence] != 0):
        raise RuntimeError("users without evidence must have zero profiles")
    if profile["shuffle_seed"] is not None:
        source = shuffle_sources(evidence, profile["shuffle_seed"])
        profiles, latest = profiles[source], latest[source]
    indices, weights = neighbours(profiles, evidence, layout, profile)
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
        "source": identity,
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
