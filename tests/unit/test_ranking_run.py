"""Verify supervisor failures without launching training or any subprocess."""

import ast
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
    ("variant", "weight", "validation_only", "shuffle_seed", "threshold"),
    [
        ("mf-text-shuffled", 0.01, False, 0, 0.0),
        ("mf-text-shuffled", 0.01, False, 11, 0.0),
        ("mf-text-shuffled", 0.01, False, 42, 0.0),
        ("mf-text", 0.003, True, 0, 0.0),
        ("mf-text", 0.03, True, 0, 0.0),
        ("mf-text", 0.01, True, 0, 0.0),
        ("mf-text", 0.003, False, 0, 0.0),
        ("mf-text", 0.01, False, 0, 0.0),
        ("lightgcn-profile", 0.01, False, 0, 0.0),
        ("lightgcn-profile", 0.003, True, 0, 0.0),
        ("lightgcn-profile-shuffled", 0.01, False, 0, 0.0),
        ("lightgcn-profile-shuffled", 0.01, False, 11, 0.0),
        ("lightgcn-profile", 0.01, False, 0, 0.7),
        ("lightgcn-profile-shuffled", 0.01, False, 0, 0.7),
    ],
)
def test_worker_uses_cache_and_rebuilds_graph(
    tmp_path, monkeypatch, variant, weight, validation_only, shuffle_seed, threshold
):
    data = tmp_path / "data/processed/amazon-instruments-v1-draft"
    data.mkdir(parents=True)
    (data / "manifest.json").write_text(json.dumps({"outputs": {}}))
    is_lightgcn = variant.startswith("lightgcn")
    artifacts = (
        tmp_path
        / "research/experiments"
        / (
            ranking_run.LIGHTGCN_EXPERIMENT
            if is_lightgcn
            else "002-pemf-cd-text-similarity"
        )
        / "artifacts"
    )
    artifacts.mkdir(parents=True)
    benchmark = SimpleNamespace(user_tokens=np.array(["[PAD]", "a", "b", "c", "empty"]))
    profiles = np.array([[0, 0], [1, 0], [1, 0], [0, 1], [0, 0]], dtype=np.float32)
    monkeypatch.setattr(ranking_run, "repository_root", lambda _: tmp_path)
    monkeypatch.setattr(ranking_run, "load_benchmark", lambda *a: benchmark)
    monkeypatch.setattr(ranking_run, "load_lightgcn_benchmark", lambda *a: benchmark)
    monkeypatch.setattr(ranking_run, "git_state", lambda _: {})
    monkeypatch.setattr(ranking_run, "environment", lambda _: {})
    monkeypatch.setattr(ranking_run, "snapshot", lambda *a: None)

    def load_cache(*args, **kwargs):
        assert kwargs["protocol"] == ranking_run.SOURCE_PROFILE_PROTOCOL
        assert (
            args[0]
            == tmp_path / "research/experiments/002-pemf-cd-text-similarity/artifacts"
        )
        return (
            profiles.copy(),
            np.array([0, 2, 3, 4, 0]),
            {
                "profile_source_run": "source",
                "profile_source_sha256": "0" * 64,
            },
        )

    monkeypatch.setattr(ranking_run, "load_profile_cache", load_cache)
    source = (
        tmp_path / "research/experiments/002-pemf-cd-text-similarity/artifacts/source"
    )
    source.mkdir(parents=True, exist_ok=True)
    np.savez(source / "profiles.npz", profiles=profiles)
    indices, weights = ranking_run.cosine_neighbours(profiles)
    np.savez(source / "neighbours.npz", indices=indices, weights=weights)

    def forbidden(*args, **kwargs):
        pytest.fail("cached profiles must skip raw reviews and encoding")

    monkeypatch.setattr(ranking_run, "training_texts", forbidden)
    monkeypatch.setattr(ranking_run, "FrozenEncoder", forbidden)
    tracker = SimpleNamespace(
        id="target", summary={}, log=lambda _: None, finish=lambda **k: None
    )
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **k: tracker))

    if threshold:
        # Add a weak positive edge which must disappear from the actual saved S.
        profiles[3] = [0.6, 0.8]
        indices, weights = ranking_run.cosine_neighbours(profiles)
        np.savez(source / "neighbours.npz", indices=indices, weights=weights)

    def train(*args, **kwargs):
        assert kwargs["benchmark"] is benchmark
        assert kwargs["settings"].similarity_weight == weight
        assert kwargs["evaluate_test"] is not validation_only
        indices, weights = kwargs["neighbours"]
        if threshold:
            assert np.count_nonzero(weights) == 2
        if not variant.endswith("-shuffled"):
            assert indices[1, 0] == 2 and indices[2, 0] == 1
            np.testing.assert_array_equal(weights[[0, 3, 4]], 0)
        elif shuffle_seed == 0:
            assert indices[2, 0] == 3 and indices[3, 0] == 2
            np.testing.assert_array_equal(weights[[0, 1, 4]], 0)
        return {"metrics": {"val/ndcg@10": 0.1}}

    if threshold:
        for previous_id, previous_threshold, attempt in [
            ("previous0", 0.0, 8),
            ("previous7", 0.7, 2),
        ]:
            previous = artifacts / previous_id
            previous.mkdir()
            (previous / "run.json").write_text(
                json.dumps(
                    {
                        "variant": variant,
                        "protocol_id": ranking_run.PROTOCOL,
                        "seed": 0,
                        "n_layers": 3,
                        "similarity_weight": weight,
                        "profile_threshold": previous_threshold,
                        "attempt": attempt,
                    }
                )
            )
    monkeypatch.setattr(ranking_run, "train_bpr", train)
    monkeypatch.setattr(ranking_run, "train_lightgcn", train)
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
                *(["--profile-threshold", str(threshold)] if threshold else []),
                "--shuffle-seed",
                str(shuffle_seed),
                *(
                    [
                        "--profile-source-graph-sha256",
                        ranking_run.sha256(source / "neighbours.npz"),
                    ]
                    if is_lightgcn
                    else []
                ),
                *(["--validation-only"] if validation_only else []),
            ]
        )
        == 0
    )
    output = artifacts / "abc01234"
    config = json.loads((output / "config.json").read_text())
    record = json.loads((output / "run.json").read_text())
    assert config["similarity_weight"] == weight
    assert config["profile_threshold"] == record["profile_threshold"] == threshold
    if threshold:
        assert "-threshold0.7-" in record["run_name"]
        assert config["attempt"] == record["attempt"] == 3
        metadata = json.loads((output / "neighbours.json").read_text())
        assert metadata["candidate_edges"] == 6
        assert metadata["retained_edges"] == 2
        assert metadata["candidate_nonempty_rows"] == 3
        assert metadata["nonempty_rows"] == 2
        unfiltered_path = output / "neighbours-unfiltered.npz"
        assert record["neighbours_unfiltered_sha256"] == ranking_run.sha256(
            unfiltered_path
        )
        assert metadata["unfiltered_sha256"] == record["neighbours_unfiltered_sha256"]
        assert metadata["filtered_sha256"] == ranking_run.sha256(
            output / "neighbours.npz"
        )
        with np.load(output / "profiles.npz") as profile_cache:
            expected = ranking_run.cosine_neighbours(profile_cache["profiles"])
        with np.load(unfiltered_path) as graph:
            np.testing.assert_array_equal(graph["indices"], expected[0])
            np.testing.assert_array_equal(graph["weights"], expected[1])
        with np.load(output / "neighbours.npz") as graph:
            np.testing.assert_array_equal(graph["indices"], expected[0])
            assert np.count_nonzero(graph["weights"]) == 2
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
        if not variant.endswith("-shuffled"):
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

    if is_lightgcn:
        assert config["model"] == "LightGCN"
        assert config["n_layers"] == record["n_layers"] == 3
        assert config["profile_representation"] == "final-propagated-user-embeddings"
        assert config["profile_source_graph_sha256"] == ranking_run.sha256(
            source / "neighbours.npz"
        )
        assert record["neighbours_sha256"] == ranking_run.sha256(
            output / "neighbours.npz"
        )
        if not variant.endswith("-shuffled") and not threshold:
            with np.load(output / "neighbours.npz") as graph:
                np.testing.assert_array_equal(graph["indices"], indices)
                np.testing.assert_array_equal(graph["weights"], weights)


@pytest.mark.parametrize("weight", ["nan", "inf", "-inf", "-0.003"])
def test_invalid_similarity_weight_is_rejected(weight):
    with pytest.raises(SystemExit):
        ranking_run.main(
            ["--variant", "mf", "--max-seconds", "10", f"--similarity-weight={weight}"]
        )


@pytest.mark.parametrize("variant", ["lightgcn-profile", "lightgcn-profile-shuffled"])
def test_lightgcn_profiles_require_pinned_source(variant):
    with pytest.raises(SystemExit):
        ranking_run.main(["--variant", variant, "--max-seconds", "10"])


def test_fixed_profile_graph_rejects_changed_neighbours(tmp_path):
    profiles = np.array([[0, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float32)
    source = tmp_path / "source"
    source.mkdir()
    np.savez(source / "profiles.npz", profiles=profiles)
    indices, weights = ranking_run.cosine_neighbours(profiles)
    np.savez(source / "neighbours.npz", indices=indices, weights=weights)
    digest = ranking_run.sha256(source / "neighbours.npz")
    indices[1, 0] = 3  # Valid IDs/row sums, but no longer immutable source bytes.
    np.savez(source / "neighbours.npz", indices=indices, weights=weights)
    with pytest.raises(ValueError, match="graph checksum mismatch"):
        ranking_run.fixed_profile_graph(tmp_path, "source", profiles, digest)


def test_fixed_profile_graph_rejects_missing_profile_neighbour(tmp_path):
    profiles = np.array([[0, 0], [1, 0], [1, 0], [0, 0]], dtype=np.float32)
    source = tmp_path / "source"
    source.mkdir()
    np.savez(source / "profiles.npz", profiles=profiles)
    indices, weights = ranking_run.cosine_neighbours(profiles)
    indices[1, 0] = 3
    np.savez(source / "neighbours.npz", indices=indices, weights=weights)
    digest = ranking_run.sha256(source / "neighbours.npz")
    with pytest.raises(ValueError, match="missing profiles"):
        ranking_run.fixed_profile_graph(tmp_path, "source", profiles, digest)


def test_lightgcn_baseline_dispatches_without_profiles(tmp_path, monkeypatch):
    data = tmp_path / "data/processed/amazon-instruments-v1-draft"
    data.mkdir(parents=True)
    (data / "manifest.json").write_text(json.dumps({"outputs": {}}))
    monkeypatch.setattr(ranking_run, "repository_root", lambda _: tmp_path)
    monkeypatch.setattr(ranking_run, "git_state", lambda _: {})
    monkeypatch.setattr(ranking_run, "environment", lambda _: {})
    monkeypatch.setattr(ranking_run, "snapshot", lambda *a: None)
    benchmark = object()
    monkeypatch.setattr(ranking_run, "load_lightgcn_benchmark", lambda *a: benchmark)

    def forbidden(*a, **k):
        pytest.fail("LightGCN baseline must not use MF training or profiles")

    monkeypatch.setattr(ranking_run, "train_bpr", forbidden)
    monkeypatch.setattr(ranking_run, "load_profile_cache", forbidden)
    tracker = SimpleNamespace(
        id="target", summary={}, log=lambda _: None, finish=lambda **k: None
    )
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=lambda **k: tracker))

    def train(*a, **k):
        assert k["benchmark"] is benchmark
        assert k["neighbours"] is None
        assert k["settings"].similarity_weight == 0
        assert k["settings"].seed == 7
        assert k["settings"].n_layers == 2
        assert not k["evaluate_test"]
        return {"metrics": {"valid/ndcg@10": 0.1}}

    monkeypatch.setattr(ranking_run, "train_lightgcn", train)
    assert (
        ranking_run.main(
            [
                "--variant",
                "lightgcn",
                "--max-seconds",
                "10",
                "--worker",
                "--run-id",
                "abc01234",
                "--device",
                "cpu",
                "--seed",
                "7",
                "--n-layers",
                "2",
                "--pilot",
            ]
        )
        == 0
    )
    output = (
        tmp_path
        / "research/experiments"
        / ranking_run.LIGHTGCN_EXPERIMENT
        / "artifacts/abc01234"
    )
    record = json.loads((output / "run.json").read_text())
    assert record["seed"] == 7 and record["n_layers"] == 2
    assert "-s7-" in record["run_name"]
    assert not (output / "profiles.npz").exists()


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


@pytest.mark.parametrize("threshold", ["nan", "inf", "-inf", "-0.1", "1.01"])
def test_invalid_profile_threshold_is_rejected(threshold):
    with pytest.raises(SystemExit):
        ranking_run.main(
            [
                "--variant",
                "lightgcn-profile",
                "--max-seconds",
                "10",
                f"--profile-threshold={threshold}",
            ]
        )


@pytest.mark.parametrize("variant", ["mf", "mf-text", "mf-text-shuffled", "lightgcn"])
@pytest.mark.parametrize("threshold", ["0", "0.7"])
def test_profile_threshold_only_applies_to_lightgcn_profiles(variant, threshold):
    with pytest.raises(SystemExit):
        ranking_run.main(
            [
                "--variant",
                variant,
                "--max-seconds",
                "10",
                "--profile-threshold",
                threshold,
            ]
        )


@pytest.mark.parametrize("variant", ["lightgcn-profile", "lightgcn-profile-shuffled"])
def test_modal_control_arguments_propagate_profile_threshold(variant):
    # Load only the pure validation function; never import Modal or touch cloud state.
    path = Path(__file__).resolve().parents[2] / "scripts/modal_train.py"
    tree = ast.parse(path.read_text())
    function = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "control_arguments"
    )
    namespace: dict[str, Any] = {"math": math, "re": re}
    exec(  # noqa: S102 - compile only the local pure function, without Modal side effects.
        compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    control = namespace["control_arguments"]
    extra = control(variant, "abc01234", "0" * 64, 0, "1" * 64, 0.7)
    assert extra[-2:] == ["--profile-threshold", "0.7"]
    assert "--profile-threshold" not in control(
        variant, "abc01234", "0" * 64, 0, "1" * 64
    )
    for invalid in [float("nan"), float("inf"), -0.1, 1.1]:
        with pytest.raises(ValueError, match="threshold"):
            control(variant, "abc01234", "0" * 64, 0, "1" * 64, invalid)
    with pytest.raises(ValueError, match="LightGCN profile"):
        control("lightgcn", "", "", 0, "", 0.7)
