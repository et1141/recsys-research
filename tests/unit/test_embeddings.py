"""Unit tests for the multi-model review embeddings store."""

import hashlib

import numpy as np
import pytest

from recsysup.core import Row
from recsysup.embeddings import _as_ascii, load_embeddings_subset
from recsysup.profiles.text import text_profiles


def _write_store(path, rows: list[tuple[str, str, list[float]]]):
    rows = sorted(rows, key=lambda r: r[0])
    ids = [r[0] for r in rows]
    digests = [hashlib.sha256(r[1].encode()).hexdigest() for r in rows]
    vectors = np.asarray([r[2] for r in rows], dtype=np.float16)
    np.savez(
        path,
        review_ids=_as_ascii(ids),
        text_sha256=_as_ascii(digests),
        vectors=vectors,
    )


def test_load_embeddings_subset_roundtrip_and_missing(tmp_path):
    store = tmp_path / "embeddings.npz"
    _write_store(
        store,
        [
            ("10", "great movie", [1.0, 0.0]),
            ("2", "bad movie", [0.0, 1.0]),
            ("25", "okay movie", [0.6, 0.8]),
        ],
    )
    loaded = load_embeddings_subset(store, {"10": "great movie", "2": "bad movie"})
    assert loaded is not None
    assert set(loaded) == {"2", "10"}
    assert loaded["10"].dtype == np.float32
    np.testing.assert_allclose(loaded["10"], [1.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(loaded["2"], [0.0, 1.0], atol=1e-3)

    assert load_embeddings_subset(store, {"999": "missing"}) is None
    assert load_embeddings_subset(store, {"10000": "too long"}) is None


def test_load_embeddings_subset_rejects_text_mismatch(tmp_path):
    store = tmp_path / "embeddings.npz"
    _write_store(store, [("1", "original text", [1.0, 0.0])])
    with pytest.raises(ValueError, match="mismatch"):
        load_embeddings_subset(store, {"1": "tampered text"})


def test_text_profiles_uses_store_without_calling_encoder(tmp_path):
    store = tmp_path / "embeddings.npz"
    _write_store(
        store,
        [
            ("0", "love sci fi", [1.0, 0.0]),
            ("1", "hate horror", [0.0, 1.0]),
        ],
    )
    rows = [Row("u1", "i1", 10, "0"), Row("u2", "i2", 11, "1")]

    def forbidden(_texts):
        raise AssertionError("encoder must not be called on full store hit")

    profiles, layout, inputs = text_profiles(
        {"unit_dedup": False},
        rows,
        ["u1", "u2"],
        {"0": "love sci fi", "1": "hate horror"},
        path=tmp_path / "unused-cache.npz",
        encode=forbidden,
        store_path=store,
    )
    assert layout == [("vector", 0, 2, -1)]
    assert set(inputs) == {"0", "1"}
    np.testing.assert_allclose(profiles[0], [1.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(profiles[1], [0.0, 1.0], atol=1e-3)
