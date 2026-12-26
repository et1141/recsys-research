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

from recsysup.core import stable_hash
from recsysup.datasets import normalize_text
from recsysup.profiles.aggregate import unit_means

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_LENGTH = 256
# Everything that changes a review embedding; part of cell ids and cache keys.
IDENTITY = {
    "encoder": ENCODER,
    "revision": ENCODER_REVISION,
    "max_length": MAX_LENGTH,
    "pooling": "masked_mean",
}
BATCH_SIZE = 32


class FrozenEncoder:
    """The model card's masked mean pooling, in FP32 without fine-tuning."""

    def __init__(
        self,
        *,
        revision: str,
        device: str = "cpu",
        cache_dir: Path | None = None,
        encoder: str = ENCODER,
        max_length: int = MAX_LENGTH,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.max_length = max_length
        options = {"revision": revision, "cache_dir": cache_dir}
        self.tokenizer = AutoTokenizer.from_pretrained(encoder, **options)
        self.model = AutoModel.from_pretrained(encoder, **options).to(device).eval()
        self.model.requires_grad_(False)

    def __call__(self, texts: list[str]) -> np.ndarray:
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with self.torch.inference_mode():
            tokens = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(tokens.dtype)
            pooled = (tokens * mask).sum(1) / mask.sum(1).clamp_min(1)
        return pooled.cpu().numpy()


def default_encoder(device: str):
    """Load the frozen encoder on the first call only (a full cache needs no model)."""
    model = None

    def encode(texts: list[str]) -> np.ndarray:
        nonlocal model
        if model is None:
            model = FrozenEncoder(revision=ENCODER_REVISION, device=device)
        return model(texts)

    return encode


def cache_path(cache_dir: Path, manifest_sha256: str, device: str) -> Path:
    """Cache file per encoder identity, device type (CPU and GPU kernels give
    slightly different floats) and dataset manifest."""
    key = stable_hash({**IDENTITY, "device": str(device).split(":")[0]}, 16)
    return Path(cache_dir) / f"minilm-{key}-{manifest_sha256[:16]}.npz"


def embed(
    texts: dict[str, str],
    path: Path,
    encode,
    *,
    store_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Unit-length review vectors; checks central store first, then per-split cache."""
    if store_path is not None and store_path.exists():
        from recsysup.embeddings import load_embeddings_subset

        loaded = load_embeddings_subset(store_path, texts)
        if loaded is not None:
            return loaded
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


def text_profiles(
    profile: dict,
    rows,
    users: list[str],
    texts: dict,
    *,
    path,
    encode,
    store_path: Path | None = None,
):
    """Same return contract as ``features.feature_profiles``."""
    if missing := {r.review_id for r in rows} - set(texts):
        raise ValueError(f"no text for {len(missing)} stage-train reviews")
    usable = {r.review_id for r in rows if normalize_text(texts[r.review_id])}
    vectors = embed(
        {rid: texts[rid] for rid in usable}, path, encode, store_path=store_path
    )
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
    return profiles, [("vector", 0, dim, -1)], inputs
