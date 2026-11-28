"""Load, validate, resolve, and hash run configurations.

A run configuration is a TOML file with these keys:

```toml
experiment_id = "001-pemf-cd-reproduction"  # experiment folder slug
variant = "pemf"                            # lowercase, hyphenated
seed = 42                                   # integer >= 0
dataset_id = "..."
dataset_version = "..."
dataset_path = "data/..."                   # relative to the repository root
protocol_id = "..."
protocol_version = "..."

[model]
name = "..."

[model.params]                              # optional; default: empty table
# Model-specific parameters. The model validates them.
```

All keys are required unless marked optional. Unknown keys are rejected.
"""

import hashlib
import json
import math
import re
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

_EXPERIMENT_ID = re.compile(r"\d{3}(-[a-z0-9]+)+")
_SLUG = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


class ConfigError(ValueError):
    """The configuration file is missing, unreadable, or invalid."""


@dataclass(frozen=True)
class ModelConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    experiment_id: str
    variant: str
    seed: int
    dataset_id: str
    dataset_version: str
    dataset_path: str
    protocol_id: str
    protocol_version: str
    model: ModelConfig

    @property
    def experiment_number(self) -> str:
        return self.experiment_id[:3]


def load_config(path: Path) -> RunConfig:
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except FileNotFoundError as error:
        raise ConfigError(f"configuration file not found: {path}") from error
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"invalid TOML in {path}: {error}") from error
    return parse_config(data)


def parse_config(data: dict[str, Any]) -> RunConfig:
    _check_keys(data, {f.name for f in fields(RunConfig)}, "configuration")

    model_table = _require(data, "model", dict, "configuration")
    _check_keys(model_table, {f.name for f in fields(ModelConfig)}, "[model]")
    params = model_table.get("params", {})
    if not isinstance(params, dict):
        raise ConfigError("[model] params must be a table")
    _check_json_values(params, "[model.params]")
    model = ModelConfig(
        name=_require_str(model_table, "name", "[model]"), params=params
    )

    seed = _require(data, "seed", int, "configuration")
    if isinstance(seed, bool) or seed < 0:
        raise ConfigError("seed must be an integer >= 0")

    config = RunConfig(
        experiment_id=_require_str(data, "experiment_id", "configuration"),
        variant=_require_str(data, "variant", "configuration"),
        seed=seed,
        dataset_id=_require_str(data, "dataset_id", "configuration"),
        dataset_version=_require_str(data, "dataset_version", "configuration"),
        dataset_path=_require_str(data, "dataset_path", "configuration"),
        protocol_id=_require_str(data, "protocol_id", "configuration"),
        protocol_version=_require_str(data, "protocol_version", "configuration"),
        model=model,
    )
    if not _EXPERIMENT_ID.fullmatch(config.experiment_id):
        raise ConfigError(
            "experiment_id must be an experiment folder slug such as "
            f"'001-pemf-cd-reproduction', got {config.experiment_id!r}"
        )
    if not _SLUG.fullmatch(config.variant):
        raise ConfigError(
            f"variant must be lowercase and hyphenated, got {config.variant!r}"
        )
    if (
        PurePosixPath(config.dataset_path).is_absolute()
        or PureWindowsPath(config.dataset_path).is_absolute()
    ):
        raise ConfigError(
            "dataset_path must be relative to the repository root, got "
            f"{config.dataset_path!r}"
        )
    return config


def resolve_config(config: RunConfig) -> dict[str, Any]:
    """Return the configuration with all defaults filled in, as plain data."""
    return asdict(config)


def config_hash(resolved: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON form. Independent of key order and layout."""
    canonical = json.dumps(
        resolved, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _check_keys(table: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ConfigError(f"unknown keys in {where}: {', '.join(unknown)}")


def _require(table: dict[str, Any], key: str, kind: type, where: str) -> Any:
    if key not in table:
        raise ConfigError(f"missing required key '{key}' in {where}")
    value = table[key]
    if not isinstance(value, kind):
        raise ConfigError(
            f"'{key}' in {where} must be of type {kind.__name__}, "
            f"got {type(value).__name__}"
        )
    return value


def _require_str(table: dict[str, Any], key: str, where: str) -> str:
    value = _require(table, key, str, where)
    if not value.strip():
        raise ConfigError(f"'{key}' in {where} must not be empty")
    return value


def _check_json_values(value: Any, where: str) -> None:
    """Allow only values with an exact, stable JSON form (no dates, NaN, inf)."""
    if isinstance(value, dict):
        for key, item in value.items():
            _check_json_values(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_json_values(item, f"{where}[{index}]")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigError(f"{where} must be a finite number")
    elif value is not None and not isinstance(value, str | int | bool):
        raise ConfigError(
            f"{where} has unsupported type {type(value).__name__}; "
            "use strings, numbers, booleans, null, arrays, or tables"
        )
