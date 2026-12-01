"""Tiny real-RecBole adapter checks; no raw-data encoding or official results."""

from pathlib import Path

import numpy as np
import pytest
import torch

from recsysup.data import sequential
from recsysup.data.sequential import SequentialBenchmark
from recsysup.training import sasrec_experiment as experiment


@pytest.fixture
def preparation(tmp_path, monkeypatch):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    benchmark = SequentialBenchmark(
        user_tokens=np.array(["[PAD]", "z-user", "a-user", "m-user"]),
        item_tokens=np.array(["[PAD]", *[f"i{i:02}" for i in range(1, 31)]]),
        train={1: list(range(1, 9)), 2: list(range(9, 17)), 3: list(range(17, 25))},
        valid={1: 25, 2: 27, 3: 29},
        test={1: 26, 2: 28, 3: 30},
        manifest={},
        manifest_sha256="tiny-fixed-chronological-split",
    )
    monkeypatch.setattr(sequential, "prepare_sequential", lambda *_: benchmark)
    root = tmp_path / "artifacts"
    directory = root / "preparation"
    directory.mkdir(parents=True)
    # Graph token order is deliberately different from both old benchmark and
    # native interaction order. Token-level expected edges are specified below.
    for name in ("real-graph.npz", "shuffled-graph.npz"):
        np.savez_compressed(
            directory / name,
            user_tokens=np.array(["[PAD]", "m-user", "z-user", "a-user"]),
            indices=np.array([[0], [2], [3], [1]], dtype=np.int64),
            weights=np.array([[0.0], [1.0], [1.0], [1.0]], dtype=np.float32),
        )
    experiment.save(
        directory / "audit.json",
        {
            "split_manifest_sha256": benchmark.manifest_sha256,
            "files": {p.name: experiment.digest(p) for p in directory.glob("*.npz")},
        },
    )
    source = Path(experiment.__file__).resolve().parents[3]
    source_file = "src/recsysup/models/sasrec_neighbour.py"
    experiment.save(
        root / "source-manifest.json",
        {"files": {source_file: experiment.digest(source / source_file)}},
    )
    try:
        yield root, benchmark
    finally:
        torch.set_num_threads(previous_threads)


def config(root, mode):
    return {
        "artifact_root": str(root),
        "raw_path": "fixture-raw.json.gz",
        "mode": mode,
        "lambda": 0 if mode in ("plain", "residual") else 0.01,
        "seed": 7,
        "device": "cpu",
        "epochs": 2,
        "patience": 3,
        "graph": "real",
        "run_id": f"tiny-{mode}",
        "max_seconds": 60,
    }


def test_native_graph_remapping_and_contexts_use_train_only(preparation, tmp_path):
    root, benchmark = preparation
    native, model = experiment.load_native(config(root, "query"), tmp_path / "native")
    assert list(native.user_tokens) != ["[PAD]", "m-user", "z-user", "a-user"]
    expected_edges = {"z-user": "a-user", "a-user": "m-user", "m-user": "z-user"}
    expected_histories = {
        str(benchmark.user_tokens[u]): [str(benchmark.item_tokens[i]) for i in history]
        for u, history in benchmark.train.items()
    }
    assert model.train_lengths[0] == 0
    assert model.neighbour_weights[0].sum() == 0
    for user in range(1, len(native.user_tokens)):
        token = str(native.user_tokens[user])
        neighbour = model.neighbour_indices[user, 0].item()
        assert str(native.user_tokens[neighbour]) == expected_edges[token]
        assert model.neighbour_weights[user, 0] == 1
        length = model.train_lengths[user].item()
        context = model.train_sequences[user, :length].tolist()
        assert [str(native.item_tokens[i]) for i in context] == expected_histories[
            token
        ]
        assert set(context).isdisjoint(native.valid[user] | native.test[user])
        assert not model.train_sequences[user, length:].any()


@pytest.mark.parametrize("mode", experiment.MODES)
def test_two_epoch_real_native_worker_restores_without_test(
    preparation, tmp_path, mode
):
    root, _ = preparation
    output = tmp_path / mode
    output.mkdir()
    experiment.save(output / "config.json", config(root, mode))
    experiment.worker(output / "config.json")
    record = experiment.read(output / "run.json")
    assert record["status"] == "finished"
    assert record["checkpoint_restore_exact"] is True
    assert record["result"]["epochs_completed"] == 2
    assert record["result"]["engine"] == "recbole"
    assert record["checkpoint_sha256"] == experiment.digest(output / "best.pt")
    assert record["parameter_max_changes"]["item_embedding.weight"] > 0
    assert all(np.isfinite(v) for v in record["result"]["metrics"].values())
    assert all(key.startswith("valid/") for key in record["result"]["metrics"])
    assert len((output / "epochs.jsonl").read_text().splitlines()) == 2
    assert (output / "valid-topk.jsonl").exists()
    assert not (output / "test-topk.jsonl").exists()
    assert not (output / "test-metrics.json").exists()
    assert not (output / "error.log").exists()
    state = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    assert not any(
        key.startswith(("neighbour_", "train_")) for key in state["state_dict"]
    )


def test_preparation_checksum_failure_is_read_only(preparation, tmp_path, monkeypatch):
    root, _ = preparation
    graph = root / "preparation/real-graph.npz"
    graph.write_bytes(graph.read_bytes() + b"tampering")
    before = {p.name: p.read_bytes() for p in graph.parent.iterdir() if p.is_file()}

    def forbidden(*_):
        pytest.fail("a damaged prepared input must be rejected before dataset loading")

    monkeypatch.setattr(sequential, "prepare_sequential", forbidden)
    with pytest.raises(ValueError, match="preparation changed: real-graph"):
        experiment.load_native(config(root, "query"), tmp_path / "rejected")
    assert before == {
        p.name: p.read_bytes() for p in graph.parent.iterdir() if p.is_file()
    }
    assert not (tmp_path / "rejected").exists()


def test_split_identity_mismatch_rejected(preparation, tmp_path):
    root, benchmark = preparation
    benchmark.manifest_sha256 = "changed-split"
    with pytest.raises(ValueError, match="split manifest changed"):
        experiment.load_native(config(root, "plain"), tmp_path / "rejected")


def test_worker_rejects_source_checksum_before_loading_data(
    preparation, tmp_path, monkeypatch
):
    root, _ = preparation
    manifest = experiment.read(root / "source-manifest.json")
    manifest["files"]["src/recsysup/models/sasrec_neighbour.py"] = "wrong"
    experiment.save(root / "source-manifest.json", manifest)
    output = tmp_path / "worker"
    output.mkdir()
    experiment.save(output / "config.json", config(root, "plain"))
    monkeypatch.setattr(
        experiment, "load_native", lambda *_: pytest.fail("source gate failed")
    )
    with pytest.raises(ValueError, match="source changed after snapshot"):
        experiment.worker(output / "config.json")
    assert not (output / "best.pt").exists()


def test_orchestration_freezes_validation_choices_before_any_test(
    preparation, monkeypatch
):
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    root, _ = preparation
    actions = []
    monkeypatch.setattr(experiment, "prepare", lambda *_: None)

    def fake_fit(run_config, deadline):
        actions.append("fit")
        output = root / "runs" / run_config["run_id"]
        output.mkdir(parents=True)
        experiment.save(output / "config.json", run_config)
        (output / "best.pt").write_bytes(run_config["run_id"].encode())
        return {
            **run_config,
            "checkpoint_sha256": experiment.digest(output / "best.pt"),
            # Equal validation scores deliberately exercise the zero-wins-ties rule.
            "result": {"metrics": {"valid/ndcg@10": 0.25}},
        }

    native_subprocess_run = experiment.subprocess.run

    def fake_evaluation(command, **kwargs):
        if "--evaluate-config" not in command:
            return native_subprocess_run(command, **kwargs)
        actions.append("test")
        selection = experiment.read(root / "selection.json")
        frozen = experiment.read(root / "frozen-selection.json")
        assert len(frozen["runs"]) == 24
        for choice in selection["choices"].values():
            assert choice["selected_lambda"] == 0
            assert choice["selected_run_id"] == choice["zero_control_run_id"]
            assert choice["positive_role"] == "positive-regularization-diagnostic"
        for row in frozen["runs"]:
            checkpoint = root / "runs" / row["run_id"] / "best.pt"
            assert row["checkpoint_sha256"] == experiment.digest(checkpoint)
        evaluation_config = Path(command[command.index("--evaluate-config") + 1])
        run_config = experiment.read(evaluation_config)
        assert run_config["frozen_checkpoint_sha256"] == experiment.digest(
            evaluation_config.parent / "best.pt"
        )
        experiment.save(
            evaluation_config.parent / "test-metrics.json", {"test/ndcg@10": 0.1}
        )

    monkeypatch.setattr(experiment, "run_process", fake_fit)
    monkeypatch.setattr(experiment.subprocess, "run", fake_evaluation)
    args = SimpleNamespace(
        artifact_root=root,
        raw_path=root / "fixture-raw.json.gz",
        device="cpu",
        pilot_only=False,
        skip_pilot=False,
        max_seconds=3600,
        deadline_utc=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
    )
    experiment.orchestrate(args)
    assert actions == ["fit"] * 35 + ["test"] * 24
    assert experiment.read(root / "operation.json")["status"] == "finished"
    assert len(experiment.read(root / "results.json")) == 24


def test_evaluation_rejects_changed_frozen_checkpoint(
    preparation, tmp_path, monkeypatch
):
    from recsysup.training import engine

    root, _ = preparation
    output = tmp_path / "evaluation"
    output.mkdir()
    run_config = config(root, "query")
    run_config["frozen_checkpoint_sha256"] = "different-checkpoint"
    experiment.save(output / "evaluation-config.json", run_config)
    (output / "best.pt").write_bytes(b"modified after freeze")
    monkeypatch.setattr(
        engine, "load_checkpoint", lambda *_: pytest.fail("hash gate failed")
    )
    with pytest.raises(ValueError, match="selected checkpoint changed"):
        experiment.worker(output / "evaluation-config.json", evaluate_only=True)
    assert not (output / "test-topk.jsonl").exists()
    assert not (output / "test-metrics.json").exists()
