"""Execute one training run and record its outputs.

Each run writes to `<experiments_dir>/<experiment_id>/artifacts/<run_id>/`:

- `config.json`: resolved configuration and its hash.
- `metrics.json`: final metrics (only when the run finishes).
- `run.json`: identity, command, timestamps, status, Git state, environment,
  and W&B tracking details.

Naming and tracking follow docs/wandb-conventions.md.
"""

import json
import secrets
import string
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import wandb

from recsysup.models import global_mean
from recsysup.tracking import provenance
from recsysup.training.config import RunConfig, config_hash, resolve_config

Mode = Literal["development", "official"]
WandbMode = Literal["disabled", "offline", "online"]
Trainer = Callable[[RunConfig, Path], dict[str, float]]

WANDB_PROJECT = "recsysup"
OFFICIAL_UNAVAILABLE = (
    "--mode official is not available yet: the official-run gate (clean Git "
    "tree, dataset provenance, online W&B tracking) is not implemented. "
    "No run was started. Use --mode development."
)

TRAINERS: dict[str, Trainer] = {
    "global-mean": global_mean.train,
}

_ID_ALPHABET = string.ascii_lowercase + string.digits


class RunError(RuntimeError):
    """The run cannot start."""


def execute_run(
    config: RunConfig,
    *,
    root: Path,
    experiments_dir: Path,
    mode: Mode,
    wandb_mode: WandbMode,
    command: Sequence[str],
) -> Path:
    """Run training and evaluation. Return the run directory."""
    if mode == "official":
        raise RunError(OFFICIAL_UNAVAILABLE)
    trainer = TRAINERS.get(config.model.name)
    if trainer is None:
        raise RunError(
            f"unknown model {config.model.name!r}; available: "
            + ", ".join(sorted(TRAINERS))
        )

    resolved = resolve_config(config)
    digest = config_hash(resolved)
    artifacts_dir = experiments_dir / config.experiment_id / "artifacts"
    attempt = next_attempt(artifacts_dir, config)
    run_id = "".join(secrets.choice(_ID_ALPHABET) for _ in range(8))
    run_name = f"{config.experiment_number}-{config.variant}-s{config.seed}-a{attempt}"
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "run_name": run_name,
        "run_class": mode,
        "experiment_id": config.experiment_id,
        "variant": config.variant,
        "seed": config.seed,
        "attempt": attempt,
        "dataset_id": config.dataset_id,
        "dataset_version": config.dataset_version,
        "protocol_id": config.protocol_id,
        "protocol_version": config.protocol_version,
        "config_hash": digest,
        "command": list(command),
        "cwd": str(Path.cwd()),
        "started_at": _now(),
        "ended_at": None,
        "status": "running",
        "error": None,
        "git": provenance.git_state(root),
        "environment": provenance.environment(root),
        "wandb": {"mode": wandb_mode, "project": WANDB_PROJECT},
    }
    run_dir = artifacts_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config.json", {"config_hash": digest, "config": resolved})
    _write_json(run_dir / "run.json", manifest)

    tracker = None
    exit_code = 1
    try:
        tracker = wandb.init(
            project=WANDB_PROJECT,
            group=config.experiment_id,
            name=run_name,
            id=run_id,
            job_type="train",
            tags=["dev"],
            config={
                **resolved,
                "config_hash": digest,
                "run_class": mode,
                "attempt": attempt,
            },
            dir=run_dir,
            mode=wandb_mode,
        )
        manifest["wandb"] = _tracking_record(tracker, wandb_mode)
        _write_json(run_dir / "run.json", manifest)

        metrics = trainer(config, root)
        _write_json(run_dir / "metrics.json", metrics)
        tracker.log(metrics)
        tracker.summary["review_status"] = "pending"
        manifest["status"] = "finished"
        exit_code = 0
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        raise
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if tracker is not None:
            tracker.finish(exit_code=exit_code)
        manifest["ended_at"] = _now()
        _write_json(run_dir / "run.json", manifest)
    return run_dir


def next_attempt(artifacts_dir: Path, config: RunConfig) -> int:
    """Next attempt number for the same variant, seed, data, and protocol."""
    key = _attempt_key(vars(config))
    attempts = [0]
    for manifest_path in sorted(artifacts_dir.glob("*/run.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if _attempt_key(manifest) == key:
                attempts.append(int(manifest["attempt"]))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise RunError(
                f"cannot read run record {manifest_path}: {error}"
            ) from error
    return max(attempts) + 1


def _attempt_key(record: dict[str, Any]) -> tuple[Any, ...]:
    names = (
        "experiment_id",
        "variant",
        "seed",
        "dataset_id",
        "dataset_version",
        "protocol_id",
        "protocol_version",
    )
    return tuple(record[name] for name in names)


def _tracking_record(tracker: Any, wandb_mode: WandbMode) -> dict[str, Any]:
    record: dict[str, Any] = {
        "mode": wandb_mode,
        "project": WANDB_PROJECT,
        "entity": None,
        "id": None,
        "url": None,
    }
    if wandb_mode == "offline":
        record["id"] = tracker.id
    elif wandb_mode == "online":
        record.update(entity=tracker.entity, id=tracker.id, url=tracker.url)
    return record


def _write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
