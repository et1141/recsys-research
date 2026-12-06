"""MiniLM text profiles with a review-embedding cache.

Semantics of main's ``text_profiles.aggregate_profiles``: encode each usable
review (nonempty normalized text), scale it to unit length, average per user
(optionally per unit first), then scale the user vector to unit length.
"""

import hashlib
import os
import uuid
from pathlib import Path

import numpy as np

from recsysup.data.amazon_magazine import normalize_text
from recsysup.data.text_profiles import FrozenEncoder
from recsysup.profiles.aggregate import unit_means

ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BATCH_SIZE = 32


def default_encoder(device: str):
    """Load the frozen encoder on the first call only (a full cache needs no model)."""
    model = None

    def encode(texts: list[str]) -> np.ndarray:
        nonlocal model
        if model is None:
            model = FrozenEncoder(revision=ENCODER_REVISION, device=device)
        return model(texts)

    return encode


def cache_path(cache_dir: Path, manifest_sha256: str) -> Path:
    return (
        Path(cache_dir) / f"minilm-{ENCODER_REVISION[:12]}-{manifest_sha256[:16]}.npz"
    )


def embed(texts: dict[str, str], path: Path, encode) -> dict[str, np.ndarray]:
    """Unit-length review vectors; cached by review id, checked by text SHA-256."""
    digests = {rid: hashlib.sha256(t.encode()).hexdigest() for rid, t in texts.items()}
    cached: dict[str, tuple[str, np.ndarray]] = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            for rid, digest, vector in zip(
                data["review_ids"], data["text_sha256"], data["vectors"], strict=True
            ):
                cached[str(rid)] = (str(digest), vector)
    for rid in texts:
        if rid in cached and cached[rid][0] != digests[rid]:
            raise ValueError(f"embedding cache text mismatch for review {rid}")
    missing = sorted(rid for rid in texts if rid not in cached)
    for start in range(0, len(missing), BATCH_SIZE):
        batch = missing[start : start + BATCH_SIZE]
        vectors = np.asarray(encode([texts[rid] for rid in batch]), dtype=np.float32)
        if (
            vectors.ndim != 2
            or len(vectors) != len(batch)
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("invalid encoder output")
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        cached.update(
            (rid, (digests[rid], v)) for rid, v in zip(batch, vectors, strict=True)
        )
    if missing:
        ids = sorted(cached)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                review_ids=np.array(ids, dtype=str),
                text_sha256=np.array([cached[r][0] for r in ids], dtype=str),
                vectors=np.stack([cached[r][1] for r in ids]),
            )
        os.replace(tmp, path)
    return {rid: cached[rid][1] for rid in texts}


def text_profiles(profile: dict, rows, users: list[str], texts: dict, *, path, encode):
    """Same return contract as ``features.feature_profiles``."""
    if missing := {r.review_id for r in rows} - set(texts):
        raise ValueError(f"no text for {len(missing)} stage-train reviews")
    usable = {r.review_id for r in rows if normalize_text(texts[r.review_id])}
    vectors = embed({rid: texts[rid] for rid in usable}, path, encode)
    by_user: dict[str, list] = {}
    for row in rows:
        if row.review_id in usable:
            unit = normalize_text(texts[row.review_id])
            by_user.setdefault(row.user, []).append((vectors[row.review_id], unit))
    dim = len(next(iter(vectors.values()))) if vectors else 0
    profiles = np.zeros((len(users), dim))
    for u, user in enumerate(users):
        if user in by_user:
            values = np.stack([v for v, _ in by_user[user]]).astype(np.float64)
            if profile["unit_dedup"]:
                values = unit_means(values, [unit for _, unit in by_user[user]])
            mean = values.mean(0)
            profiles[u] = mean / max(np.linalg.norm(mean), 1e-12)
    inputs = {rid: hashlib.sha256(texts[rid].encode()).hexdigest() for rid in usable}
    return profiles, [("vector", 0, dim, -1)], inputs, usable
