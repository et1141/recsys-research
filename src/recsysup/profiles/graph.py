"""Profile neighbour graph of one stage, built from stage-train rows only."""

import hashlib
from pathlib import Path

import numpy as np

from recsysup.core import Graph, SpecError, StageData, canonical_json, stable_hash
from recsysup.profiles.features import feature_profiles, load_table
from recsysup.profiles.text import IDENTITY, cache_path, default_encoder, text_profiles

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


def mix_block(parts, rows: slice) -> np.ndarray:
    """Weighted sum of part similarities; a part counts only where both users
    have evidence in it. ``parts``: (weight, profiles, layout, evidence, profile)."""
    total = 0.0
    for weight, profiles, layout, evidence, profile in parts:
        sim = similarity_block(profiles, rows, layout, profile)
        total = total + weight * sim * (evidence[rows, None] & evidence[None, :])
    return total


def neighbours(profiles, evidence, layout, profile: dict, similarity=None):
    """Top-k / thresholded positive-similarity neighbours; ties by ascending position.

    ``similarity(rows) -> [rows, n]`` replaces ``similarity_block`` (mix profiles).
    """
    k, threshold = profile["graph"]["k"], profile["graph"]["min_similarity"]
    n = len(evidence)
    chosen: list[tuple[np.ndarray, np.ndarray]] = []
    for start in range(0, n, BLOCK):
        rows = slice(start, start + BLOCK)
        block = (
            similarity(rows)
            if similarity is not None
            else similarity_block(profiles, rows, layout, profile)
        )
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


def neighbour_overlap(a: Graph, b: Graph) -> dict:
    """How much two graphs over the same users agree on neighbour sets.

    Per user with edges in both graphs: Jaccard of the neighbour sets and the
    weight of ``a`` that falls on neighbours shared with ``b``.
    """
    if not np.array_equal(a.user_tokens, b.user_tokens):
        raise ValueError("graphs cover different users")
    jaccard, shared_weight = [], []
    for row in range(len(a.user_tokens)):
        ma, mb = a.weights[row] > 0, b.weights[row] > 0
        if not ma.any() or not mb.any():
            continue
        na, nb = set(a.indices[row, ma].tolist()), set(b.indices[row, mb].tolist())
        jaccard.append(len(na & nb) / len(na | nb))
        keep = np.isin(a.indices[row, ma], list(nb))
        shared_weight.append(float(a.weights[row, ma][keep].sum()))
    j = np.array(jaccard)
    return {
        "users_compared": len(j),
        "jaccard_mean": float(j.mean()) if len(j) else 0.0,
        "jaccard_median": float(np.median(j)) if len(j) else 0.0,
        "share_with_any_common": float((j > 0).mean()) if len(j) else 0.0,
        "shared_weight_mean": float(np.mean(shared_weight)) if len(j) else 0.0,
    }


def input_identity(profile: dict, entry) -> dict:
    """What a profile reads besides the split: the encoder or a pinned feature table."""
    if profile["source"] == "mix":
        return {"parts": [input_identity(p["profile"], entry) for p in profile["parts"]]}
    if profile["source"] == "minilm":
        return dict(IDENTITY)
    name = profile["table"]
    if name not in entry.feature_tables:
        raise SpecError(f"dataset {entry.name} has no feature table {name!r}")
    return {"table": name, "table_sha256": entry.feature_tables[name]}


def _user_profiles(
    profile, rows, users, entry, manifest, cache_dir, device, texts, encoder, root
):
    """(profiles, layout, inputs) of one minilm or features profile."""
    if profile["source"] == "minilm":
        if texts is None:
            from recsysup.datasets import raw_texts as texts
        review_texts = texts(entry, {r.review_id for r in rows})
        return text_profiles(
            profile,
            rows,
            users,
            review_texts,
            path=cache_path(cache_dir, manifest, device),
            encode=encoder or default_encoder(device),
        )
    if root is None:
        from recsysup.datasets import data_root

        root = data_root()
    identity = input_identity(profile, entry)
    path = Path(root) / entry.directory / "features" / f"{identity['table']}.npz"
    table = load_table(path, identity["table_sha256"])
    return feature_profiles(profile, rows, users, table)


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
    position = {user: i for i, user in enumerate(users)}
    mix = profile["source"] == "mix"
    parts = profile["parts"] if mix else [{"weight": 1.0, "profile": profile}]
    built = []
    for part in parts:
        profiles, layout, inputs = _user_profiles(
            part["profile"],
            rows,
            users,
            entry,
            stage.manifest_sha256,
            cache_dir,
            device,
            texts,
            encoder,
            root,
        )
        # Builders see only stage.train; the held-out mutation tests guard that.
        evidence = np.zeros(len(users), dtype=bool)
        latest = np.full(len(users), -np.inf)
        for r in rows:
            if r.review_id in inputs:
                evidence[position[r.user]] = True
                latest[position[r.user]] = max(latest[position[r.user]], r.time)
        if np.any(profiles[~evidence] != 0):
            raise RuntimeError("users without evidence must have zero profiles")
        built.append([part["weight"], profiles, layout, evidence, inputs, latest])
    evidence = np.any([b[3] for b in built], axis=0)
    latest = np.max([b[5] for b in built], axis=0)
    if mix:
        # One digest per review over the parts that read it, in part order.
        inputs = {}
        for i, b in enumerate(built):
            for rid, digest in b[4].items():
                inputs[rid] = inputs.get(rid, "") + f"{i}:{digest};"
    else:
        inputs = built[0][4]
    if profile["shuffle"]:
        # The same permutation moves every part, so a user's profiles stay together.
        source = shuffle_sources(evidence, seed)
        latest = latest[source]
        for b in built:
            b[1], b[3] = b[1][source], b[3][source]
    if mix:
        terms = [(w, p, lay, ev, part["profile"])
                 for (w, p, lay, ev, _, _), part in zip(built, parts, strict=True)]
        indices, weights = neighbours(
            None, evidence, None, profile, similarity=lambda r: mix_block(terms, r)
        )
    else:
        indices, weights = neighbours(built[0][1], evidence, built[0][2], profile)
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
