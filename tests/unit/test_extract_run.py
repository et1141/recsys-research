"""Run directory launcher: run.json to a supervisor command."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "extract_run.py"
spec = importlib.util.spec_from_file_location("extract_run", SCRIPT)
extract_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract_run)


def make_run(tmp_path, **overrides):
    run = tmp_path / "toy-run"
    run.mkdir()
    for name in ("reviews.jsonl", "features.json", "state.txt", "meta.json"):
        (run / name).write_text("{}")
    config = {
        "dataset": "toy-v1",
        "input": "reviews.jsonl",
        "features": "features.json",
        "state_file": "state.txt",
        "model_id": "model-v1",
        "model_metadata": "meta.json",
        "url": "http://gateway:8080",
        "args": ["--concurrency", 4],
    }
    config.update(overrides)
    return run, config


def test_command_resolves_paths_and_keeps_db_local(tmp_path):
    run, config = make_run(tmp_path)
    command = extract_run.build_command(run, config, tmp_path / "local", 600)
    assert command[command.index("--db") + 1] == str(
        tmp_path / "local" / "toy-run" / "extraction.sqlite"
    )
    assert command[command.index("--backup") + 1] == str(run / "extraction.sqlite")
    client = command[command.index("--") + 1 :]
    assert client[client.index("--input") + 1] == str(run / "reviews.jsonl")
    assert client[client.index("--model-metadata") + 1] == str(run / "meta.json")
    assert client[-2:] == ["--concurrency", "4"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"url": None}, "missing: url"),
        ({"typo": 1}, "unknown keys: typo"),
        ({"input": "absent.jsonl"}, "input not found"),
    ],
)
def test_invalid_config_is_rejected(tmp_path, change, message):
    run, config = make_run(tmp_path)
    config.update(change)
    config = {key: value for key, value in config.items() if value is not None}
    with pytest.raises(ValueError, match=message):
        extract_run.build_command(run, config, tmp_path, 600)


def test_dry_run_prints_supervisor_command(tmp_path):
    run, config = make_run(tmp_path)
    (run / "run.json").write_text(json.dumps(config))
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            str(run),
            "--dry-run",
            "--local-root",
            str(tmp_path / "local"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "extraction_supervisor.py" in result.stdout
    assert "--dataset toy-v1" in result.stdout
