import hashlib
import json
import zipfile

import numpy as np
import pytest

from recsysup.data.amazon_magazine import sha256
from recsysup.data.profile_cache import load_profile_cache, shuffle_profiles
from recsysup.data.text_profiles import ENCODER, cosine_neighbours


@pytest.fixture
def cache(tmp_path):
    directory = tmp_path / "artifacts" / "source1"
    directory.mkdir(parents=True)
    recipe = tmp_path / "text_profiles.py"
    recipe.write_bytes(b"exact recipe\n")
    with zipfile.ZipFile(directory / "source.zip", "w") as archive:
        archive.writestr("src/recsysup/data/text_profiles.py", recipe.read_bytes())
    tokens = np.array(["[PAD]", "a", "b", "c", "empty"])
    profiles = np.zeros((5, 384), dtype=np.float32)
    profiles[1, 0] = profiles[2, 0] = profiles[3, 1] = 1
    np.savez_compressed(
        directory / "profiles.npz",
        profiles=profiles,
        counts=np.array([0, 2, 3, 4, 0]),
        user_tokens=tokens,
    )
    manifest = {"outputs": {"train": "trainhash", "test": "testhash"}}
    config = {
        "variant": "mf-text",
        "run_class": "development",
        "experiment_id": "002-pemf-cd-text-similarity",
        "protocol_id": "protocol",
        "protocol_version": "2-draft",
        "dataset_id": "amazon-instruments",
        "dataset_version": "v1-draft",
        "split_identity": manifest["outputs"],
        "encoder": ENCODER,
        "encoder_revision": "revision",
        "pilot": False,
        "neighbours": 20,
    }
    config["config_hash"] = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    record = {
        **{
            key: config[key]
            for key in (
                "variant",
                "run_class",
                "experiment_id",
                "protocol_id",
                "config_hash",
            )
        },
        "run_id": "source1",
        "status": "finished",
        "exit_code": 0,
        "review_status": "accepted",
        "manifest_sha256": "manifesthash",
        "manifest": manifest,
    }
    for name, value in (("config", config), ("run", record)):
        (directory / f"{name}.json").write_text(json.dumps(value))
    options = {
        "user_tokens": tokens,
        "manifest": manifest,
        "manifest_sha256": "manifesthash",
        "protocol": "protocol",
        "encoder_revision": "revision",
        "recipe_path": recipe,
    }
    return directory, options


def load(cache, digest=None, run="source1"):
    directory, options = cache
    return load_profile_cache(
        directory.parent, run, digest or sha256(directory / "profiles.npz"), **options
    )


def test_cache_accepts_valid_source_and_returns_independent_arrays(cache):
    profiles, counts, provenance = load(cache)
    assert provenance["profile_source_run"] == "source1"
    assert provenance["profile_source_sha256"] == sha256(cache[0] / "profiles.npz")
    profiles[:] = 0
    counts[:] = 0
    original, original_counts, _ = load(cache)
    assert original[1, 0] == 1
    assert original_counts[1] == 2


def test_cache_accepts_one_nested_download_folder(cache):
    directory, options = cache
    nested = directory / directory.name
    nested.mkdir()
    for path in directory.iterdir():
        if path.is_file():
            path.rename(nested / path.name)
    load_profile_cache(
        directory.parent, directory.name, sha256(nested / "profiles.npz"), **options
    )


@pytest.mark.parametrize("source", ["../source1", "a/b", "a\\b", ".", "a" * 65])
def test_cache_rejects_unbounded_source_ids(cache, source):
    with pytest.raises(ValueError, match="basename"):
        load(cache, run=source)


def test_cache_rejects_wrong_hash_and_token_map(cache):
    with pytest.raises(ValueError, match="checksum"):
        load(cache, digest="0" * 64)
    cache[1]["user_tokens"] = np.array(["[PAD]", "b", "a", "c", "empty"])
    with pytest.raises(ValueError, match="token mapping"):
        load(cache)


@pytest.mark.parametrize(
    "field,value",
    [
        ("review_status", "pending"),
        ("status", "failed"),
        ("run_id", "other"),
        ("variant", "mf-text-shuffled"),
        ("manifest_sha256", "other"),
        ("config_hash", "other"),
    ],
)
def test_cache_rejects_source_metadata_tampering(cache, field, value):
    path = cache[0] / "run.json"
    record = json.loads(path.read_text())
    record[field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        load(cache)


def test_cache_rejects_config_and_recipe_tampering(cache):
    path = cache[0] / "config.json"
    original = path.read_text()
    config = json.loads(original)
    config["encoder_revision"] = "wrong"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="config hash"):
        load(cache)
    path.write_text(original)
    cache[1]["recipe_path"].write_bytes(b"modified recipe")
    with pytest.raises(ValueError, match="recipe"):
        load(cache)


@pytest.mark.parametrize(
    "field,value",
    [
        ("encoder_revision", "wrong"),
        ("split_identity", {"train": "different"}),
        ("protocol_id", "different"),
    ],
)
def test_cache_rejects_wrong_identity_with_consistent_config_hash(cache, field, value):
    path = cache[0] / "config.json"
    config = json.loads(path.read_text())
    del config["config_hash"]
    config[field] = value
    config["config_hash"] = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()
    ).hexdigest()
    path.write_text(json.dumps(config))
    record_path = cache[0] / "run.json"
    record = json.loads(record_path.read_text())
    record["config_hash"] = config["config_hash"]
    record_path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="configuration identity"):
        load(cache)


@pytest.mark.parametrize(
    "fault",
    ["nan", "dimension", "normalization", "empty", "negative", "float-count", "pad"],
)
def test_cache_rejects_malformed_arrays_even_with_matching_hash(cache, fault):
    path = cache[0] / "profiles.npz"
    with np.load(path) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if fault == "nan":
        arrays["profiles"][1, 0] = np.nan
    elif fault == "dimension":
        arrays["profiles"] = arrays["profiles"][:, :2]
    elif fault == "normalization":
        arrays["profiles"][1, 0] = 2
    elif fault == "empty":
        arrays["profiles"][4, 0] = 1
    elif fault == "negative":
        arrays["counts"][1] = -1
    elif fault == "float-count":
        arrays["counts"] = arrays["counts"].astype(float)
    else:
        arrays["counts"][0] = 1
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError):
        load(cache)


def test_uniform_permutation_moves_counts_vectors_and_rebuilds_graph():
    # Seed zero's uniform permutation of [1,2,3] is [3,1,2].
    profiles = np.array([[0, 0], [1, 0], [1, 0], [0, 1], [0, 0]], dtype=float)
    counts = np.array([0, 2, 3, 4, 0])
    np.random.seed(123)
    before = np.random.get_state()
    shuffled, shuffled_counts, mapping = shuffle_profiles(profiles, counts, seed=0)
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    np.testing.assert_array_equal(mapping, [0, 3, 1, 2, 4])
    np.testing.assert_array_equal(shuffled_counts, [0, 4, 2, 3, 0])
    np.testing.assert_array_equal(shuffled, [[0, 0], [0, 1], [1, 0], [1, 0], [0, 0]])
    indices, weights = cosine_neighbours(shuffled, k=20)
    assert indices[2, 0] == 3 and indices[3, 0] == 2
    np.testing.assert_array_equal(weights[[0, 1, 4]], 0)
    np.testing.assert_array_equal(profiles[1], [1, 0])
    with pytest.raises(ValueError):
        shuffle_profiles(profiles, counts, seed=-1)
