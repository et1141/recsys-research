"""Frozen training-review profiles and a bounded-memory cosine neighbour graph."""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from recsysup.data.amazon_magazine import latest_per_pair, load_reviews, normalize_text

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


def training_texts(raw: Path, train_pairs: set[tuple[str, str]]):
    """Select exact deduplicated training pairs, never held-out review text."""
    selected = [
        r for r in latest_per_pair(load_reviews(raw)) if (r.user, r.item) in train_pairs
    ]
    if {(r.user, r.item) for r in selected} != train_pairs:
        raise ValueError("raw reviews do not cover all training pairs")
    return [(r.user, r.text) for r in selected if normalize_text(r.text)]


def aggregate_profiles(
    reviews: Sequence[tuple[str, str]],
    user_tokens: Sequence[str],
    encode: Callable[[list[str]], np.ndarray],
    *,
    batch_size: int = 8,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean unit-length review vectors; unit-length final user profiles."""
    lookup = {str(token): i for i, token in enumerate(user_tokens)}
    counts = np.zeros(len(user_tokens), dtype=np.int64)
    profiles = None
    for start in range(0, len(reviews), batch_size):
        batch = reviews[start : start + batch_size]
        vectors = np.asarray(encode([text for _, text in batch]), dtype=np.float32)
        if (
            vectors.ndim != 2
            or len(vectors) != len(batch)
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("invalid encoder output")
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        if profiles is None:
            profiles = np.zeros((len(user_tokens), vectors.shape[1]), dtype=np.float32)
        ids = np.array([lookup[user] for user, _ in batch])
        np.add.at(profiles, ids, vectors)
        np.add.at(counts, ids, 1)
        if progress:
            progress(min(start + batch_size, len(reviews)), len(reviews))
    if profiles is None:
        raise ValueError("no usable training review text")
    profiles /= np.maximum(counts[:, None], 1)
    profiles /= np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1e-12)
    return profiles, counts


def cosine_neighbours(profiles: np.ndarray, *, k: int = 20, block_size: int = 256):
    """Exact positive-cosine top-k; ties use ascending user ID, self excluded."""
    if k < 1 or block_size < 1 or not np.isfinite(profiles).all():
        raise ValueError("invalid graph inputs")
    norms = np.linalg.norm(profiles, axis=1, keepdims=True)
    vectors = profiles / np.maximum(norms, 1e-12)
    n = len(vectors)
    indices = np.zeros((n, k), dtype=np.int64)
    weights = np.zeros((n, k), dtype=np.float32)
    for start in range(0, n, block_size):
        scores = vectors[start : start + block_size] @ vectors.T
        for offset, row in enumerate(scores):
            anchor = start + offset
            row[anchor] = 0
            eligible = np.flatnonzero(row > 0)
            if len(eligible) > k:
                threshold = np.partition(row[eligible], -k)[-k]
                eligible = eligible[row[eligible] >= threshold]
            chosen = eligible[np.lexsort((eligible, -row[eligible]))[:k]]
            indices[anchor, : len(chosen)] = chosen
            if len(chosen):
                weights[anchor, : len(chosen)] = row[chosen] / row[chosen].sum()
    return indices, weights


class FrozenEncoder:
    """The model card's masked mean pooling, in FP32 without fine-tuning."""

    def __init__(
        self, *, revision: str, device: str = "cpu", cache_dir: Path | None = None
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        options = {"revision": revision, "cache_dir": cache_dir}
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER, **options)
        self.model = AutoModel.from_pretrained(ENCODER, **options).to(device).eval()
        self.model.requires_grad_(False)

    def __call__(self, texts: list[str]) -> np.ndarray:
        inputs = self.tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(self.device)
        with self.torch.inference_mode():
            tokens = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(tokens.dtype)
            pooled = (tokens * mask).sum(1) / mask.sum(1).clamp_min(1)
        return pooled.cpu().numpy()
