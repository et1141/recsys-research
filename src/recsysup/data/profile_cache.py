"""Read a reviewed profile artifact and permute its profiled user assignments."""

import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from recsysup.data.amazon_magazine import sha256
from recsysup.data.text_profiles import ENCODER


def load_profile_cache(
    artifacts: Path,
    source_run: str,
    expected_sha256: str,
    *,
    user_tokens: np.ndarray,
    manifest: dict,
    manifest_sha256: str,
    protocol: str,
    encoder_revision: str,
    recipe_path: Path,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Validate immutable source evidence; never extract ZIPs or write the source."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", source_run):
        raise ValueError("profile source run must be a bounded basename")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("profile source SHA256 must be lowercase hexadecimal")
    base = artifacts.resolve()
    directory = base / source_run
    # Downloaded Modal artifacts can have one repeated run-ID directory.
    if not (directory / "profiles.npz").is_file():
        directory = directory / source_run
    if not directory.resolve().is_relative_to(base):
        raise ValueError("profile source escapes artifact directory")
    profile_path = directory / "profiles.npz"
    if sha256(profile_path) != expected_sha256:
        raise ValueError("profile source checksum mismatch")
    record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    expected_record = {
        "run_id": source_run,
        "variant": "mf-text",
        "run_class": "development",
        "status": "finished",
        "exit_code": 0,
        "review_status": "accepted",
        "protocol_id": protocol,
        "experiment_id": "002-pemf-cd-text-similarity",
    }
    if any(record.get(key) != value for key, value in expected_record.items()):
        raise ValueError("profile source is not an accepted finished text run")
    config_hash = config.get("config_hash")
    actual_config_hash = hashlib.sha256(
        json.dumps(
            {key: value for key, value in config.items() if key != "config_hash"},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if config_hash != actual_config_hash or record.get("config_hash") != config_hash:
        raise ValueError("profile source config hash mismatch")
    expected_config = {
        "variant": "mf-text",
        "run_class": "development",
        "experiment_id": "002-pemf-cd-text-similarity",
        "protocol_id": protocol,
        "protocol_version": "2-draft",
        "dataset_id": "amazon-instruments",
        "dataset_version": "v1-draft",
        "split_identity": manifest["outputs"],
        "encoder": ENCODER,
        "encoder_revision": encoder_revision,
        "pilot": False,
        "neighbours": 20,
    }
    if any(config.get(key) != value for key, value in expected_config.items()):
        raise ValueError("profile source configuration identity mismatch")
    if (
        record.get("manifest_sha256") != manifest_sha256
        or record.get("manifest") != manifest
    ):
        raise ValueError("profile source manifest mismatch")
    recipe = recipe_path.read_bytes()
    with zipfile.ZipFile(directory / "source.zip") as archive:
        archived = archive.read("src/recsysup/data/text_profiles.py")
    if archived != recipe:
        raise ValueError("profile source encoder recipe mismatch")
    with np.load(profile_path, allow_pickle=False) as cache:
        profiles = cache["profiles"].copy()
        counts = cache["counts"].copy()
        tokens = cache["user_tokens"].copy()
    if (
        tokens.dtype.kind not in "US"
        or tokens.ndim != 1
        or not np.array_equal(tokens, np.asarray(user_tokens).astype(str))
        or len(tokens) < 1
        or tokens[0] != "[PAD]"
        or len(np.unique(tokens)) != len(tokens)
    ):
        raise ValueError("profile source user token mapping mismatch")
    if (
        profiles.shape != (len(tokens), 384)
        or profiles.dtype.kind != "f"
        or not np.isfinite(profiles).all()
        or counts.shape != (len(tokens),)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or counts[0] != 0
    ):
        raise ValueError("invalid cached profiles or counts")
    nonempty = counts > 0
    if (
        not nonempty.any()
        or not np.allclose(np.linalg.norm(profiles[nonempty], axis=1), 1, atol=1e-5)
        or np.any(profiles[~nonempty] != 0)
    ):
        raise ValueError("cached profiles must be normalized with zero empty rows")
    provenance = {
        "profile_source_run": source_run,
        "profile_source_sha256": expected_sha256,
        "profile_source_config_hash": config_hash,
        "profile_recipe_sha256": hashlib.sha256(recipe).hexdigest(),
    }
    return profiles, counts, provenance


def shuffle_profiles(
    profiles: np.ndarray, counts: np.ndarray, *, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly permute real profiled IDs using an independent generator."""
    if seed < 0:
        raise ValueError("shuffle seed must be nonnegative")
    source_index_for_target = np.arange(len(counts), dtype=np.int64)
    profiled = np.flatnonzero(counts > 0)
    profiled = profiled[profiled != 0]
    source_index_for_target[profiled] = np.random.default_rng(seed).permutation(
        profiled
    )
    return (
        profiles[source_index_for_target].copy(),
        counts[source_index_for_target].copy(),
        source_index_for_target,
    )
