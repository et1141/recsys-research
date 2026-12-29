"""Profile neighbour graph of one stage, built from stage-train rows only."""

import hashlib
import json
import os
import sys
import uuid
from functools import cache
from pathlib import Path

import numpy as np

from recsysup.core import Graph, SpecError, StageData, canonical_json, stable_hash
from recsysup.datasets import sha256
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
    if profile["source"] == "minilm":
        return dict(IDENTITY)
    name = profile["table"]
    if name not in entry.feature_tables:
        raise SpecError(f"dataset {entry.name} has no feature table {name!r}")
    return {"table": name, "table_sha256": entry.feature_tables[name]}


def store_file(entry, root: Path | None = None) -> Path | None:
    """The central MiniLM embedding store of a dataset, or None if there is none."""
    from recsysup.embeddings import embeddings_dir

    store_dataset = getattr(entry, "store_dataset", None)
    if not store_dataset:
        return None
    path = embeddings_dir(store_dataset, "all-MiniLM-L6-v2", root) / "embeddings.npz"
    return path if path.exists() else None


def store_sha256(entry) -> str | None:
    """Digest of the central store file. Its metadata.json is written later than
    the file, so the digest recorded there can be stale."""
    path = store_file(entry)
    return None if path is None else sha256(path)


@cache
def code_sha256(package: Path = Path(__file__).parents[1]) -> str:
    """Digest of the source files that determine a graph."""
    files = sorted((package / "profiles").glob("*.py"))
    files += [package / f"{name}.py" for name in ("core", "datasets", "embeddings")]
    return stable_hash([[path.name, sha256(path)] for path in files])


def graph_digest(tokens, indices, weights) -> str:
    digest = hashlib.sha256(canonical_json(tokens.tolist()).encode())
    digest.update(indices.tobytes() + weights.tobytes())
    return digest.hexdigest()


def graph_path(
    profile: dict, stage: StageData, entry, *, seed: int, cache_dir: Path, device: str
) -> Path:
    """Cache file named by a hash of everything that determines the graph."""
    key = {
        "profile": profile,
        "manifest_sha256": stage.manifest_sha256,
        "stage": stage.stage,
        "input": input_identity(profile, entry),
        # Only the shuffle uses the seed; other graphs are shared between seeds.
        "seed": seed if profile["shuffle"] else None,
        "code": code_sha256(),
    }
    if profile["source"] == "minilm":
        key["device"] = str(device).split(":")[0]
        key["store_sha256"] = store_sha256(entry)
    return Path(cache_dir) / f"graph-{stable_hash(key)}.npz"


def load_graph(path: Path) -> Graph | None:
    """The saved graph, or None if the file is absent or damaged."""
    try:
        with np.load(path, allow_pickle=False) as data:
            graph = Graph(
                data["user_tokens"],
                data["indices"],
                data["weights"],
                json.loads(str(data["info"])),
            )
        digest = graph_digest(graph.user_tokens, graph.indices, graph.weights)
        if digest != graph.info["graph_hash"]:
            raise ValueError("content differs from its graph hash")
    except FileNotFoundError:
        return None
    except Exception as error:  # noqa: BLE001 - damaged files raise many types
        print(f"WARNING: ignoring graph {path}: {error!r}", file=sys.stderr, flush=True)
        return None
    return graph


def save_graph(graph: Graph, path: Path) -> bool:
    """Publish the graph atomically; a failed write only gives a warning."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    user_tokens=graph.user_tokens,
                    indices=graph.indices,
                    weights=graph.weights,
                    info=np.array(json.dumps(graph.info)),
                )
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    except OSError as error:
        print(f"WARNING: cannot save graph: {error!r}", file=sys.stderr, flush=True)
        return False
    return True


def cached_graph(
    profile: dict, stage: StageData, entry, *, seed: int, cache_dir: Path, device: str
) -> Graph:
    """``build_graph`` with a disk cache in ``cache_dir``, shared between runs."""
    options = {"seed": seed, "cache_dir": cache_dir, "device": device}
    path = graph_path(profile, stage, entry, **options)
    graph = load_graph(path)
    if graph is None:
        built = build_graph(profile, stage, entry, **options)
        # If another run finished first, use its graph: builds on different
        # machines can differ in the last float bits.
        graph = load_graph(path)
        if graph is None:
            # A store replaced during the build would make the key wrong.
            same_key = graph_path(profile, stage, entry, **options) == path
            saved = same_key and save_graph(built, path)
            print(f"graph: built, {'' if saved else 'NOT '}saved: {path}", flush=True)
            return built
    print(f"graph: loaded: {path}", flush=True)
    return graph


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
    if profile["source"] == "minilm":
        if texts is None:
            from recsysup.datasets import raw_texts as texts
        review_texts = texts(entry, {r.review_id for r in rows})
        built = text_profiles(
            profile,
            rows,
            users,
            review_texts,
            path=cache_path(cache_dir, stage.manifest_sha256, device),
            encode=encoder or default_encoder(device),
            store_path=store_file(entry, root),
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
    for r in rows:
        if r.review_id in inputs:
            evidence[position[r.user]] = True
            latest[position[r.user]] = max(latest[position[r.user]], r.time)
    if np.any(profiles[~evidence] != 0):
        raise RuntimeError("users without evidence must have zero profiles")
    if profile["shuffle"]:
        source = shuffle_sources(evidence, seed)
        profiles, latest = profiles[source], latest[source]
    indices, weights = neighbours(profiles, evidence, layout, profile)
    tokens = np.array(users, dtype=str)
    graph = Graph(tokens, indices, weights, {})
    edges = int((weights > 0).sum())
    info = {
        "spec_hash": stable_hash(profile),
        "input_hash": stable_hash(
            sorted(
                [r.review_id, r.user, inputs[r.review_id]]
                for r in rows
                if r.review_id in inputs
            )
        ),
        "graph_hash": graph_digest(tokens, indices, weights),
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
