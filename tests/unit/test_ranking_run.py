"""Verify supervisor failures without launching training or any subprocess."""

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from recsysup.training import ranking_run


@pytest.mark.parametrize(
    "extra", [[], ["--profile-source-run", "source"], ["--shuffle-seed", "-1"]]
)
def test_shuffled_cli_requires_source_identity(extra):
    with pytest.raises(SystemExit):
        ranking_run.main(
            ["--variant", "mf-text-shuffled", "--max-seconds", "10", *extra]
        )


def test_shuffled_worker_uses_cache_and_rebuilds_graph(tmp_path, monkeypatch):
    data = tmp_path / "data/processed/amazon-instruments-v1-draft"
    data.mkdir(parents=True)
    (data / "manifest.json").write_text(json.dumps({"outputs": {}}))
    artifacts = tmp_path / "research/experiments/002-pemf-cd-text-similarity/artifacts"
    artifacts.mkdir(parents=True)
    benchmark = SimpleNamespace(user_tokens=np.array(["[PAD]", "a", "b", "c", "empty"]))
    profiles = np.array([[0, 0], [1, 0], [1, 0], [0, 1], [0, 0]], dtype=np.float32)
    monkeypatch.setattr(ranking_run, "repository_root", lambda _: tmp_path)
    monkeypatch.setattr(ranking_run, "load_benchmark", lambda *a: benchmark)
    monkeypatch.setattr(ranking_run, "git_state", lambda _: {})
    monkeypatch.setattr(ranking_run, "environment", lambda _: {})
    monkeypatch.setattr(ranking_run, "snapshot", lambda *a: None)
    monkeypatch.setattr(
        ranking_run,
        "load_profile_cache",
        lambda *a, **k: (
            profiles.copy(),
            np.array([0, 2, 3, 4, 0]),
            {
                "profile_source_run": "source",
                "profile_source_sha256": "0" * 64,
            },
        ),
    )
    tracker = SimpleNamespace(
        id="target", summary={}, log=lambda _: None, finish=lambda **k: None
    )
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **k: tracker))

    def train(*args, **kwargs):
        assert kwargs["benchmark"] is benchmark
        assert kwargs["settings"].similarity_weight == 0.01
        indices, weights = kwargs["neighbours"]
        assert indices[2, 0] == 3 and indices[3, 0] == 2
        np.testing.assert_array_equal(weights[[0, 1, 4]], 0)
        return {"metrics": {"val/ndcg@10": 0.1}}

    monkeypatch.setattr(ranking_run, "train_bpr", train)
    assert (
        ranking_run.main(
            [
                "--variant",
                "mf-text-shuffled",
                "--profile-source-run",
                "source",
                "--profile-source-sha256",
                "0" * 64,
                "--max-seconds",
                "10",
                "--worker",
                "--run-id",
                "target",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    output = artifacts / "target"
    config = json.loads((output / "config.json").read_text())
    record = json.loads((output / "run.json").read_text())
    assert config["source_index_for_target"] == [0, 3, 1, 2, 4]
    assert record["source_index_for_target"] == config["source_index_for_target"]
    assert record["shuffle_seed"] == 0
    with np.load(output / "profiles.npz") as cache:
        np.testing.assert_array_equal(cache["counts"], [0, 4, 2, 3, 0])
    with np.load(output / "permutation.npz") as cache:
        np.testing.assert_array_equal(cache["source_index_for_target"], [0, 3, 1, 2, 4])


def test_supervisor_retains_failure_before_worker_initialization(tmp_path, monkeypatch):
    class FailedChild:
        def wait(self, timeout):
            return 7

    monkeypatch.setattr(ranking_run, "repository_root", lambda _: tmp_path)
    monkeypatch.setattr(ranking_run.subprocess, "Popen", lambda *a, **k: FailedChild())
    assert ranking_run.main(["--variant", "mf", "--max-seconds", "10"]) == 7
    path = next(tmp_path.glob("research/experiments/*/artifacts/*/run.json"))
    record = json.loads(path.read_text())
    assert record["status"] == "failed"
    assert record["exit_code"] == 7
    assert (path.parent / "process.log").exists()


def test_supervisor_times_out_and_terminates_only_owned_child(tmp_path, monkeypatch):
    class SlowChild:
        terminated = False

        def wait(self, timeout):
            if not self.terminated:
                raise subprocess.TimeoutExpired("fake-worker", timeout)
            return -15

        def terminate(self):
            self.terminated = True

    child = SlowChild()
    monkeypatch.setattr(ranking_run, "repository_root", lambda _: tmp_path)
    monkeypatch.setattr(ranking_run.subprocess, "Popen", lambda *a, **k: child)
    assert ranking_run.main(["--variant", "mf-text", "--max-seconds", "1"]) == 124
    assert child.terminated
    path = next(tmp_path.glob("research/experiments/*/artifacts/*/run.json"))
    record = json.loads(path.read_text())
    assert record["status"] == "timed-out"
    assert record["exit_code"] == 124
    assert record["ended_at"]
