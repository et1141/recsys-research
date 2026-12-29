"""Extensible multi-model review-embedding store.

Layout under ``<data_root>/embeddings/<store_dataset>/<model_slug>/``:

- ``embeddings.npz``: sorted ``review_ids`` (ASCII bytes), ``text_sha256`` (ASCII
  bytes), and L2-normalized ``vectors`` (``float16`` or ``float32``).
- ``metadata.json``: dataset, raw file checksum, encoder identity, dtype, counts,
  and ``embeddings_sha256``.
"""

import hashlib
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from recsysup.datasets import DATASETS, _raw_records, data_root, normalize_text, sha256
from recsysup.profiles.text import ENCODER, ENCODER_REVISION, MAX_LENGTH, FrozenEncoder
from recsysup.run import write_json

MODELS: dict[str, dict] = {
    "all-MiniLM-L6-v2": {
        "encoder": ENCODER,
        "revision": ENCODER_REVISION,
        "max_length": MAX_LENGTH,
        "pooling": "masked_mean",
    },
}


def embeddings_dir(
    store_dataset: str, model_slug: str, root: Path | None = None
) -> Path:
    base = data_root() if root is None else Path(root)
    return base / "embeddings" / store_dataset / model_slug


def _as_ascii(values: list[str]) -> np.ndarray:
    width = max((len(v) for v in values), default=1)
    return np.array(values, dtype=f"S{width}")


def _decode_id(value) -> str:
    return value.decode("ascii") if isinstance(value, (bytes, np.bytes_)) else str(value)


def load_embeddings_subset(
    path: Path, texts: dict[str, str]
) -> dict[str, np.ndarray] | None:
    """Fast vectorized subset load from a sorted ``embeddings.npz`` store.

    Returns ``None`` if any requested ``review_id`` is absent; raises
    ``ValueError`` if a stored ``text_sha256`` disagrees with ``texts``.
    """
    if not texts:
        return {}
    req_ids = sorted(texts)
    with np.load(path, allow_pickle=False) as data:
        stored_ids = data["review_ids"]
        if len(stored_ids) == 0:
            return None
        query = (
            np.array(req_ids, dtype=stored_ids.dtype)
            if stored_ids.dtype.kind == "S"
            else np.array(req_ids, dtype=str)
        )
        # If any query string is longer than stored fixed width, it cannot match.
        if stored_ids.dtype.kind == "S":
            max_w = stored_ids.dtype.itemsize
            if any(len(r) > max_w for r in req_ids):
                return None
        positions = np.searchsorted(stored_ids, query)
        if np.any(positions >= len(stored_ids)):
            return None
        if not np.array_equal(stored_ids[positions], query):
            return None
        stored_digests = data["text_sha256"][positions]
        vectors = data["vectors"][positions].astype(np.float32, copy=False)
    result: dict[str, np.ndarray] = {}
    for rid, raw_digest, vec in zip(req_ids, stored_digests, vectors, strict=True):
        expected = hashlib.sha256(texts[rid].encode()).hexdigest()
        actual = _decode_id(raw_digest)
        if actual != expected:
            raise ValueError(f"embedding store text mismatch for review {rid}")
        result[rid] = vec
    return result


def compute_embeddings(
    dataset_name: str,
    model_slug: str = "all-MiniLM-L6-v2",
    *,
    device: str = "cuda",
    batch_size: int = 512,
    dtype: str = "float16",
    overwrite: bool = False,
    root: Path | None = None,
) -> dict:
    """Compute and atomically persist review embeddings for all non-blank rows."""
    if dataset_name not in DATASETS:
        raise ValueError(f"unknown dataset {dataset_name!r}; known: {sorted(DATASETS)}")
    if model_slug not in MODELS:
        raise ValueError(f"unknown model {model_slug!r}; known: {sorted(MODELS)}")
    if dtype not in ("float16", "float32"):
        raise ValueError("dtype must be 'float16' or 'float32'")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    entry = DATASETS[dataset_name]
    spec = MODELS[model_slug]
    out_dir = embeddings_dir(entry.store_dataset, model_slug, root)
    npz_path = out_dir / "embeddings.npz"
    meta_path = out_dir / "metadata.json"
    if npz_path.exists() and not overwrite:
        raise FileExistsError(f"{npz_path} exists (pass --overwrite to replace)")

    started = time.monotonic()
    print(f"Reading raw reviews for {dataset_name} ({entry.raw})...", flush=True)
    items: list[tuple[str, str, str]] = []
    n_blank = 0
    for rid, record in _raw_records(entry):
        text = record.get("reviewText") or ""
        if not normalize_text(text):
            n_blank += 1
            continue
        digest = hashlib.sha256(text.encode()).hexdigest()
        items.append((rid, digest, text))

    # Sort by text length to minimize transformer padding inside batches.
    items.sort(key=lambda row: len(row[2]))
    total = len(items)
    print(
        f"Collected {total:,} non-blank reviews ({n_blank:,} blank skipped) "
        f"in {time.monotonic() - started:.1f}s; loading {spec['encoder']} on {device}...",
        flush=True,
    )
    hf_cache = os.environ.get("HF_HOME")
    model_cache = Path(hf_cache) / "hub" if hf_cache else None
    encoder = FrozenEncoder(
        revision=spec["revision"],
        device=device,
        cache_dir=model_cache,
        encoder=spec["encoder"],
        max_length=spec["max_length"],
    )

    np_dtype = np.float16 if dtype == "float16" else np.float32
    vectors: np.ndarray | None = None
    encode_start = time.monotonic()
    last_log = 0
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_texts = [items[i][2] for i in range(start, end)]
        vecs = np.asarray(encoder(batch_texts), dtype=np.float32)
        if vecs.ndim != 2 or len(vecs) != (end - start) or not np.isfinite(vecs).all():
            raise ValueError(f"invalid encoder output for batch {start}:{end}")
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
        if vectors is None:
            vectors = np.empty((total, vecs.shape[1]), dtype=np_dtype)
        vectors[start:end] = vecs.astype(np_dtype)
        if end - last_log >= 50_000 or end == total:
            elapsed = time.monotonic() - encode_start
            rate = end / max(elapsed, 1e-6)
            eta = (total - end) / max(rate, 1e-6)
            print(
                f"Encoded {end:,}/{total:,} ({100.0 * end / max(total, 1):.1f}%) "
                f"at {rate:,.0f} rev/s (elapsed {elapsed:.1f}s, ETA {eta:.1f}s)",
                flush=True,
            )
            last_log = end

    if vectors is None:
        raise ValueError("no non-blank reviews to embed")

    # Store sorted by review_id for fast O(M log N) np.searchsorted lookup.
    order = sorted(range(total), key=lambda i: items[i][0])
    sorted_ids = [items[i][0] for i in order]
    sorted_digests = [items[i][1] for i in order]
    sorted_vectors = vectors[np.asarray(order, dtype=np.int64)]

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz = npz_path.with_name(f"{npz_path.name}.{uuid.uuid4().hex}.tmp")
    with tmp_npz.open("wb") as f:
        np.savez(
            f,
            review_ids=_as_ascii(sorted_ids),
            text_sha256=_as_ascii(sorted_digests),
            vectors=sorted_vectors,
        )
    digest = sha256(tmp_npz)
    os.replace(tmp_npz, npz_path)

    metadata = {
        "dataset": dataset_name,
        "store_dataset": entry.store_dataset,
        "raw_path": entry.raw,
        "raw_sha256": entry.raw_sha256,
        "model_slug": model_slug,
        "encoder": spec["encoder"],
        "revision": spec["revision"],
        "max_length": spec["max_length"],
        "pooling": spec["pooling"],
        "dtype": dtype,
        "device": str(device),
        "dim": int(sorted_vectors.shape[1]),
        "n_reviews": total,
        "n_blank_skipped": n_blank,
        "bytes": npz_path.stat().st_size,
        "embeddings_sha256": digest,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    write_json(meta_path, metadata)
    print(f"Saved {npz_path} ({metadata['bytes'] / (1 << 20):.1f} MiB)", flush=True)
    return metadata
