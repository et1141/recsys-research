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


@pytest.mark.parametrize(
    ("variant", "weight", "validation_only", "shuffle_seed"),
    [
        ("mf-text-shuffled", 0.01, False, 0),
        ("mf-text-shuffled", 0.01, False, 11),
        ("mf-text-shuffled", 0.01, False, 42),
        ("mf-text", 0.003, True, 0),
        ("mf-text", 0.03, True, 0),
        ("mf-text", 0.01, True, 0),
        ("mf-text", 0.003, False, 0),
        ("mf-text", 0.01, False, 0),
    ],
)
def test_worker_uses_cache_and_rebuilds_graph(
    tmp_path, monkeypatch, variant, weight, validation_only, shuffle_seed
):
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

    def load_cache(*args, **kwargs):
        assert kwargs["protocol"] == ranking_run.PROTOCOL
        return (
            profiles.copy(),
            np.array([0, 2, 3, 4, 0]),
            {
                "profile_source_run": "source",
                "profile_source_sha256": "0" * 64,
            },
        )

    monkeypatch.setattr(ranking_run, "load_profile_cache", load_cache)

    def forbidden(*args, **kwargs):
        pytest.fail("cached profiles must skip raw reviews and encoding")

    monkeypatch.setattr(ranking_run, "training_texts", forbidden)
    monkeypatch.setattr(ranking_run, "FrozenEncoder", forbidden)
    tracker = SimpleNamespace(
        id="target", summary={}, log=lambda _: None, finish=lambda **k: None
    )
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **k: tracker))

    def train(*args, **kwargs):
        assert kwargs["benchmark"] is benchmark
        assert kwargs["settings"].similarity_weight == weight
        assert kwargs["evaluate_test"] is not validation_only
        indices, weights = kwargs["neighbours"]
        if variant == "mf-text":
            assert indices[1, 0] == 2 and indices[2, 0] == 1
            np.testing.assert_array_equal(weights[[0, 3, 4]], 0)
        elif shuffle_seed == 0:
            assert indices[2, 0] == 3 and indices[3, 0] == 2
            np.testing.assert_array_equal(weights[[0, 1, 4]], 0)
        return {"metrics": {"val/ndcg@10": 0.1}}

    monkeypatch.setattr(ranking_run, "train_bpr", train)
    assert (
        ranking_run.main(
            [
                "--variant",
                variant,
                "--profile-source-run",
                "source",
                "--profile-source-sha256",
                "0" * 64,
                "--max-seconds",
                "10",
                "--worker",
                "--run-id",
                "abc01234",
                "--device",
                "cpu",
                *(["--similarity-weight", str(weight)] if weight != 0.01 else []),
                "--shuffle-seed",
                str(shuffle_seed),
                *(["--validation-only"] if validation_only else []),
            ]
        )
        == 0
    )
    output = artifacts / "abc01234"
    config = json.loads((output / "config.json").read_text())
    record = json.loads((output / "run.json").read_text())
    assert config["similarity_weight"] == weight
    assert config["validation_only"] is validation_only
    assert config["profile_source_run"] == "source"
    assert config["profile_source_sha256"] == "0" * 64
    assert config["protocol_id"] == (
        ranking_run.TUNING_PROTOCOL
        if validation_only or weight != 0.01
        else ranking_run.PROTOCOL
    )
    assert f"lambda{weight:g}" in record["run_name"]
    assert config["protocol_id"] in record["run_name"]
    assert not list(output.glob("test*"))
    assert not any(
        key.startswith("test/")
        for key in json.loads((output / "metrics.json").read_text())
    )
    with np.load(output / "profiles.npz") as cache:
        if variant == "mf-text":
            np.testing.assert_array_equal(cache["profiles"], profiles)
            np.testing.assert_array_equal(cache["counts"], [0, 2, 3, 4, 0])
            assert not (output / "permutation.npz").exists()
            assert "shuffle_seed" not in config
        else:
            assert record["shuffle_seed"] == shuffle_seed
            assert f"-p{shuffle_seed}-" in record["run_name"]
            assert (
                record["source_index_for_target"] == config["source_index_for_target"]
            )
            if shuffle_seed == 0:
                assert config["source_index_for_target"] == [0, 3, 1, 2, 4]
                np.testing.assert_array_equal(cache["counts"], [0, 4, 2, 3, 0])
            with np.load(output / "permutation.npz") as permutation:
                np.testing.assert_array_equal(
                    permutation["source_index_for_target"],
                    config["source_index_for_target"],
                )


@pytest.mark.parametrize("weight", ["nan", "inf", "-inf", "-0.003"])
def test_invalid_similarity_weight_is_rejected(weight):
    with pytest.raises(SystemExit):
        ranking_run.main(
            ["--variant", "mf", "--max-seconds", "10", f"--similarity-weight={weight}"]
        )


@pytest.mark.parametrize(
    "run_id", ["target", "ABC01234", "abc0123", "abc012345", "abc0123g"]
)
def test_invalid_run_id_is_rejected(run_id):
    with pytest.raises(SystemExit):
        ranking_run.main(["--variant", "mf", "--max-seconds", "10", "--run-id", run_id])


def test_parent_honors_explicit_run_id_and_rejects_existing_output(
    tmp_path, monkeypatch
):
    commands = []

    def launch(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(wait=lambda **kwargs: 7)

    monkeypatch.setattr(ranking_run, "repository_root", lambda _: tmp_path)
    monkeypatch.setattr(ranking_run.subprocess, "Popen", launch)
    argv = ["--variant", "mf", "--max-seconds", "10", "--run-id", "abc01234"]
    assert ranking_run.main(argv) == 7
    path = tmp_path / "research/experiments/001-pemf-cd-reproduction/artifacts/abc01234"
    assert json.loads((path / "run.json").read_text())["run_id"] == "abc01234"
    assert commands[0][-2:] == ["--run-id", "abc01234"]
    with pytest.raises(FileExistsError):
        ranking_run.main(argv)
    assert len(commands) == 1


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
