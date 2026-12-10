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
TEXT_ENCODERS: dict[str, dict] = {
    "minilm": {
        "encoder": ENCODER,
        "revision": ENCODER_REVISION,
        "max_length": MAX_LENGTH,
        "pooling": "masked_mean",
    },
    "qwen3_06b": {
        "encoder": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "max_length": 512,
        "pooling": "last_token",
        "dtype": "bfloat16",
    },
    "bge_base": {
        "encoder": "BAAI/bge-base-en-v1.5",
        "revision": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        "max_length": 512,
        "pooling": "cls",
    },
}
IDENTITY = TEXT_ENCODERS["minilm"]
BATCH_SIZE = 32


def pool_hidden(tokens, attention_mask, pooling: str):
    """Pool token hidden states: masked_mean, cls, or last_token."""
    if pooling == "masked_mean":
        mask = attention_mask.unsqueeze(-1).to(tokens.dtype)
        return (tokens * mask).sum(1) / mask.sum(1).clamp_min(1)
    if pooling == "cls":
        return tokens[:, 0]
    if pooling == "last_token":
        left_padded = bool(
            (attention_mask[:, -1].sum() == attention_mask.shape[0]).item()
        )
        if left_padded:
            return tokens[:, -1]
        seq_lengths = attention_mask.sum(dim=1) - 1
        batch = tokens.shape[0]
        return tokens[range(batch), seq_lengths]
    raise ValueError(f"unknown pooling {pooling!r}")


class FrozenEncoder:
    """Frozen HF text encoder with configurable pooling, in eval/inference mode."""

    def __init__(
        self,
        *,
        encoder: str = ENCODER,
        revision: str = ENCODER_REVISION,
        max_length: int = MAX_LENGTH,
        pooling: str = "masked_mean",
        dtype: str = "float32",
        device: str = "cpu",
        cache_dir: Path | None = None,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.max_length = max_length
        self.pooling = pooling
        options = {"revision": revision, "cache_dir": cache_dir}
        self.tokenizer = AutoTokenizer.from_pretrained(encoder, **options)
        if pooling == "last_token":
            self.tokenizer.padding_side = "left"
            if (
                self.tokenizer.pad_token is None
                and self.tokenizer.eos_token is not None
            ):
                self.tokenizer.pad_token = self.tokenizer.eos_token
        model_kwargs = dict(options)
        if dtype == "bfloat16" and str(device).startswith("cuda"):
            model_kwargs["torch_dtype"] = torch.bfloat16
        self.model = (
            AutoModel.from_pretrained(encoder, **model_kwargs).to(device).eval()
        )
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
            pooled = pool_hidden(tokens, inputs["attention_mask"], self.pooling)
        return pooled.float().cpu().numpy()


def default_encoder(device: str, *, source: str = "minilm"):
    """Load the frozen encoder on the first call only (a full cache needs no model)."""
    spec = TEXT_ENCODERS[source]
    model = None

    def encode(texts: list[str]) -> np.ndarray:
        nonlocal model
        if model is None:
            model = FrozenEncoder(
                encoder=spec["encoder"],
                revision=spec["revision"],
                max_length=spec["max_length"],
                pooling=spec["pooling"],
                dtype=spec.get("dtype", "float32"),
                device=device,
            )
        return model(texts)

    return encode


def cache_path(
    cache_dir: Path, manifest_sha256: str, device: str, *, source: str = "minilm"
) -> Path:
    """Cache file per encoder identity, device type (CPU and GPU kernels give
    slightly different floats) and dataset manifest."""
    identity = TEXT_ENCODERS[source]
    key = stable_hash({**identity, "device": str(device).split(":")[0]}, 16)
    return Path(cache_dir) / f"{source}-{key}-{manifest_sha256[:16]}.npz"


def embed(
    texts: dict[str, str], path: Path, encode, *, batch_size: int = BATCH_SIZE
) -> dict[str, np.ndarray]:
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
    missing = sorted(
        (rid for rid in texts if rid not in cached),
        key=lambda rid: (len(texts[rid]), rid),
    )
    for start in range(0, len(missing), batch_size):
        batch = missing[start : start + batch_size]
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
    return profiles, [("vector", 0, dim, -1)], inputs
