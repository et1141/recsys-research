"""Offline checks for bounded snapshot transport and Modal command configuration."""

import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("modal")
SPEC = importlib.util.spec_from_file_location(
    "modal_sasrec", Path(__file__).resolve().parents[2] / "scripts/modal_sasrec.py"
)
assert SPEC is not None and SPEC.loader is not None
wrapper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wrapper)


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    for name in (
        "pyproject.toml",
        "uv.lock",
        "src/recsysup/training/sasrec_run.py",
        "scripts/modal_sasrec.py",
        "docs/wandb-conventions.md",
        "research/experiments/007-sasrec-profile/experiment.md",
        ".env",
        "unrelated.txt",
        "data/private.csv",
        "research/experiments/007-sasrec-profile/artifacts/private.json",
        "src/recsysup/__pycache__/private.pyc",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    monkeypatch.setattr(
        wrapper,
        "git",
        lambda root, *args: "abc123" if args[0] == "rev-parse" else " M fixture",
    )
    return tmp_path, wrapper.build_snapshot(tmp_path)


def test_snapshot_is_deterministic_allowlisted_and_hash_verified(snapshot, tmp_path):
    root, (payload, sha, commit) = snapshot
    assert wrapper.build_snapshot(root) == (payload, sha, commit)
    output = tmp_path / "extracted"
    manifest = wrapper.extract_snapshot(payload, sha, output)
    assert manifest["run_class"] == "development"
    assert manifest["dirty"] is True
    assert manifest["commit"] == "abc123"
    assert (output / "src/recsysup/training/sasrec_run.py").read_text() == "fixture"
    assert ".env" not in manifest["files"]
    assert "unrelated.txt" not in manifest["files"]
    assert not any(
        "artifacts" in name or "__pycache__" in name or name.startswith("data/")
        for name in manifest["files"]
    )


def test_corrupt_transport_rejected_before_extraction(snapshot, tmp_path):
    _, (payload, sha, _) = snapshot
    with pytest.raises(ValueError, match="checksum"):
        wrapper.extract_snapshot(payload + b"corrupt", sha, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def make_zip(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, value in files.items():
            archive.writestr(name, value)
    payload = stream.getvalue()
    return payload, hashlib.sha256(payload).hexdigest()


def test_unsafe_members_and_manifest_tampering_rejected(tmp_path):
    payload, sha = make_zip({"../escape.py": "bad"})
    with pytest.raises(ValueError, match="unsafe"):
        wrapper.extract_snapshot(payload, sha, tmp_path)
    manifest = {"run_class": "development", "files": {"code.py": "0" * 64}}
    payload, sha = make_zip(
        {"code.py": "changed", "source-manifest.json": json.dumps(manifest)}
    )
    with pytest.raises(ValueError, match="member checksum"):
        wrapper.extract_snapshot(payload, sha, tmp_path)


@pytest.mark.parametrize("seconds", [0, 1801])
def test_budget_limits(seconds):
    with pytest.raises(ValueError, match="max-seconds"):
        wrapper.validate_options("train", "sasrec", seconds, "online", 0, 100)


def test_pilot_disables_tracking_and_test_selection():
    with pytest.raises(ValueError, match="disabled"):
        wrapper.validate_options("pilot", "sasrec-profile", 300, "online", 0, 100)
    command = wrapper.training_command(
        "sasrec-profile", 300, "disabled", 0, 100, "pilot", "a" * 64
    )
    assert "--pilot" in command
    assert command[command.index("--epochs") + 1] == "1"
    assert command[command.index("--raw-path") + 1] == wrapper.RAW_PATH
    assert command[command.index("--source-sha256") + 1] == "a" * 64
    assert command[command.index("--device") + 1] == "cuda"


def test_train_preserves_epoch_budget_and_has_no_pilot_flag():
    command = wrapper.training_command(
        "sasrec-profile-shuffled", 1200, "online", 0, 100, "train", "b" * 64
    )
    assert "--pilot" not in command
    assert command[command.index("--epochs") + 1] == "100"
