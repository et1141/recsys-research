"""Provenance of a run: Git state and environment versions."""

import hashlib
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

CORE_PACKAGES = ("recsysup", "numpy", "wandb")


class ProvenanceError(RuntimeError):
    """Required provenance could not be recorded."""


def repository_root(start: Path) -> Path:
    try:
        return Path(_git(start, "rev-parse", "--show-toplevel"))
    except ProvenanceError as error:
        raise ProvenanceError(
            f"runs must start inside the RECSYSUP Git repository: {error}"
        ) from error


def git_state(root: Path) -> dict[str, Any]:
    """Commit SHA and dirty flag. Dirty includes staged and untracked files."""
    commit = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--untracked-files=normal")
    return {"commit": commit, "dirty": bool(status)}


def environment(root: Path) -> dict[str, Any]:
    lock = root / "uv.lock"
    return {
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": {name: _package_version(name) for name in CORE_PACKAGES},
        "uv_lock_sha256": (
            hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else None
        ),
        "cpu": {"machine": platform.machine(), "processor": platform.processor()},
    }


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git(cwd: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
        )
    except FileNotFoundError as error:
        raise ProvenanceError("git is not installed or not on PATH") from error
    if result.returncode != 0:
        raise ProvenanceError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()
