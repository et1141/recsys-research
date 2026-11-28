import hashlib
import tomllib
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from recsysup.training.config import (
    ConfigError,
    config_hash,
    load_config,
    parse_config,
    resolve_config,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_ratings" / "config.toml"

REQUIRED_KEYS = [
    "experiment_id",
    "variant",
    "seed",
    "dataset_id",
    "dataset_version",
    "dataset_path",
    "protocol_id",
    "protocol_version",
    "model",
]


def valid_data() -> dict[str, Any]:
    return {
        "experiment_id": "001-example",
        "variant": "mf",
        "seed": 42,
        "dataset_id": "ratings",
        "dataset_version": "v1",
        "dataset_path": "data/ratings/v1",
        "protocol_id": "holdout",
        "protocol_version": "1",
        "model": {"name": "global-mean", "params": {"factors": 8, "lr": 0.01}},
    }


def test_fixture_loads_and_resolves_default_params() -> None:
    config = load_config(FIXTURE)
    assert config.experiment_id == "000-synthetic-fixture"
    assert config.experiment_number == "000"
    assert config.protocol_id == "synthetic-fixture"
    assert config.protocol_version == "1"
    assert resolve_config(config)["model"] == {"name": "global-mean", "params": {}}


def test_resolved_config_contains_every_field() -> None:
    resolved = resolve_config(parse_config(valid_data()))
    assert resolved == valid_data()


def test_native_recbole_null_parameter_is_preserved() -> None:
    data = valid_data()
    data["model"]["params"] = {"train_neg_sample_args": None}
    resolved = resolve_config(parse_config(data))
    assert resolved["model"]["params"]["train_neg_sample_args"] is None
    assert config_hash(resolved) == config_hash(data)


@pytest.mark.parametrize("key", REQUIRED_KEYS)
def test_missing_required_key_is_rejected(key: str) -> None:
    data = valid_data()
    del data[key]
    with pytest.raises(ConfigError, match=f"missing required key '{key}'"):
        parse_config(data)


def test_missing_model_name_is_rejected() -> None:
    data = valid_data()
    del data["model"]["name"]
    with pytest.raises(ConfigError, match="missing required key 'name'"):
        parse_config(data)


def test_unknown_keys_are_rejected() -> None:
    data = valid_data()
    data["learning_rate"] = 0.1
    with pytest.raises(ConfigError, match="unknown keys in configuration"):
        parse_config(data)
    data = valid_data()
    data["model"]["lr"] = 0.1
    with pytest.raises(ConfigError, match=r"unknown keys in \[model\]"):
        parse_config(data)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("seed", "42", "must be of type int"),
        ("seed", True, "integer >= 0"),
        ("seed", -1, "integer >= 0"),
        ("protocol_version", 1, "must be of type str"),
        ("dataset_version", 1.0, "must be of type str"),
        ("protocol_id", " ", "must not be empty"),
        ("experiment_id", "pemf", "experiment folder slug"),
        ("experiment_id", "01-pemf", "experiment folder slug"),
        ("experiment_id", "001-../x", "experiment folder slug"),
        ("experiment_id", "001-PEMF", "experiment folder slug"),
        ("variant", "PEMF", "lowercase and hyphenated"),
        ("variant", "pemf_cd", "lowercase and hyphenated"),
        ("dataset_path", "/data/ratings", "relative to the repository root"),
        ("dataset_path", "C:\\data\\ratings", "relative to the repository root"),
        ("model", "global-mean", "must be of type dict"),
    ],
)
def test_invalid_values_are_rejected(key: str, value: Any, message: str) -> None:
    data = valid_data()
    data[key] = value
    with pytest.raises(ConfigError, match=message):
        parse_config(data)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), date(2026, 1, 1)])
def test_params_without_stable_json_form_are_rejected(value: Any) -> None:
    data = valid_data()
    data["model"]["params"]["bad"] = [1, {"nested": value}]
    with pytest.raises(ConfigError, match=r"\[model.params\]\.bad\[1\]\.nested"):
        parse_config(data)


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.toml")


def test_invalid_toml_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("seed = = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(path)


def test_hash_ignores_key_order_and_toml_layout() -> None:
    first = """
experiment_id = "001-example"
variant = "mf"
seed = 42
dataset_id = "ratings"
dataset_version = "v1"
dataset_path = "data/ratings/v1"
protocol_id = "holdout"
protocol_version = "1"
[model]
name = "global-mean"
params = { factors = 8, lr = 0.01 }
"""
    second = """
# Same values, different order and layout.
protocol_version = "1"
protocol_id    = "holdout"
seed = 42
variant = "mf"
dataset_path = "data/ratings/v1"
dataset_version = "v1"
dataset_id = "ratings"
experiment_id = "001-example"

[model.params]
lr = 1e-2
factors = 8

[model]
name = "global-mean"
"""
    hashes = {
        config_hash(resolve_config(parse_config(tomllib.loads(text))))
        for text in (first, second)
    }
    assert len(hashes) == 1


def test_hash_is_sha256_of_the_canonical_json() -> None:
    # Pins the canonical form: a change would make old and new hashes incomparable.
    canonical = (
        '{"dataset_id":"ratings","dataset_path":"data/ratings/v1",'
        '"dataset_version":"v1","experiment_id":"001-example",'
        '"model":{"name":"global-mean","params":{"factors":8,"lr":0.01}},'
        '"protocol_id":"holdout","protocol_version":"1","seed":42,"variant":"mf"}'
    )
    digest = config_hash(resolve_config(parse_config(valid_data())))
    assert digest == hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("seed", 43),
        ("variant", "pemf"),
        ("dataset_version", "v2"),
        ("protocol_version", "2"),
        ("model", {"name": "global-mean", "params": {"factors": 9, "lr": 0.01}}),
    ],
)
def test_hash_changes_when_a_value_changes(key: str, value: Any) -> None:
    base = config_hash(resolve_config(parse_config(valid_data())))
    data = valid_data()
    data[key] = value
    assert config_hash(resolve_config(parse_config(data))) != base
