import json
import sys
import types
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from recsysup import run
from recsysup.core import PROTOCOL, Graph, Row, Split
from recsysup.spec import Cell

ROWS = [Row(u, f"i{k}", k, f"{u}{k}") for u in "ab" for k in range(4)]
SPLIT = Split(
    "toy",
    "m" * 64,
    tuple(r for r in ROWS if r.time < 2),
    tuple(r for r in ROWS if r.time == 2),
    tuple(r for r in ROWS if r.time == 3),
)
VERSIONS = {f"versions.{n}" for n in ("python", "recbole", "torch", "numpy", "wandb")}
COMMON = {
    "experiment",
    "dataset",
    "stage",
    "method",
    "variant",
    "profile",
    "cell_id",
    "run_key",
    "seed",
    "manifest_sha256",
    "eval_identity",
    "graph_sha256",
    "git_commit",
    "git_dirty",
    "executor",
    "device",
    "encoder_device",
    *VERSIONS,
}


class FakeRun:
    def __init__(self, **kwargs):
        self.kwargs, self.id, self.url = kwargs, "abc123", None
        self.summary, self.logged, self.metrics, self.exit_code = {}, [], [], None

    def define_metric(self, name, **kwargs):
        self.metrics.append((name, kwargs))

    def log(self, row):
        self.logged.append(row)

    def finish(self, exit_code=0):
        self.exit_code = exit_code


class FakeModel(torch.nn.Module):
    def __init__(self, config, dataset):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(3))
        self.neighbours = self.contexts = None

    def set_neighbours(self, indices, weights):
        self.neighbours = (indices, weights)

    def set_train_contexts(self, sequences, lengths):
        self.contexts = (sequences, lengths)


@pytest.fixture
def fakes(monkeypatch):
    state = {"runs": [], "views": []}

    def init(**kwargs):
        state["runs"].append(FakeRun(**kwargs))
        return state["runs"][-1]

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=init))
    monkeypatch.setattr(run, "load_split", lambda name: SPLIT)
    monkeypatch.setitem(run.DATASETS, "toy", None)

    def build_view(stage, kind, directory, model, params):
        state["views"].append((stage, kind, model, params))
        config = {"device": "cpu", "MAX_ITEM_LIST_LENGTH": 3}
        return SimpleNamespace(
            config=config,
            dataset=None,
            user_tokens=np.array(["[PAD]", "a", "b"]),
            eval_identity="e" * 64,
        )

    monkeypatch.setattr(run, "build_view", build_view)
    monkeypatch.setattr(run, "train_contexts", lambda native, n: ("seq", "len"))
    graph = Graph(
        np.array(["a", "b"]),
        np.array([[1], [0]]),
        np.array([[1.0], [1.0]], dtype=np.float32),
        {
            "graph_hash": "g" * 64,
            "source": {"encoder": "e"},
            "stats": {"edges": 2, "users_with_evidence": 2},
            "future_leakage": {"edges": 0.5, "weight": 0.25},
        },
    )

    def build_graph(*args, **kwargs):
        state["graph_seed"] = kwargs["seed"]
        return graph

    monkeypatch.setattr(run, "build_graph", build_graph)
    monkeypatch.setattr(run, "model_class", lambda method: FakeModel)
    monkeypatch.setattr(
        run.provenance, "git_state", lambda root: {"commit": "c" * 40, "dirty": False}
    )

    def fit(native, model, run_dir, *, stage, on_epoch, max_seconds, save_topk):
        with torch.no_grad():
            model.weight += 1
        on_epoch({"epoch": 1, "train/loss": 1.0})
        split = "valid" if stage == 1 else "test"
        return {
            "metrics": {f"{split}/ndcg@10": 0.1, f"{split}/hitrate@10": 0.2},
            "best_epoch": 1,
            "epochs_completed": 1,
            "truncated": False,
            "elapsed_seconds": 0.1,
            "history": [],
        }

    monkeypatch.setattr(run.engine, "fit", fit)
    return state


def cell(**changes):
    base = Cell(
        "013-demo",
        "sasrec",
        "sasrec+text",
        "toy",
        "m" * 64,
        {"similarity_weight": 0.1, "neighbour_mode": "query"},
        {"source": "minilm", "graph": {"k": 20}},
        {"encoder": "e"},
        seed=0,
    )
    return replace(base, **changes)


def test_stage1_record_and_flat_wandb_config(fakes, tmp_path):
    record = run.run_cell(cell(seed=7), runs_root=tmp_path, wandb_mode="disabled")
    assert fakes["graph_seed"] == 7  # the shuffle control permutes by the run seed
    tracker = fakes["runs"][0]
    config = tracker.kwargs["config"]
    assert set(config) == COMMON | {
        "profile_spec.source",
        "profile_spec.graph.k",
        "profile_inputs.encoder",
    }
    assert config["profile"] == "text" and config["stage"] == 1
    assert tracker.kwargs["group"] == "013-demo"
    assert tracker.kwargs["name"] == f"sasrec+text-{cell().cell_id[:6]}-st1-s7"
    assert tracker.kwargs["job_type"] == "train"
    assert "tags" not in tracker.kwargs
    assert ("*", {"step_metric": "epoch"}) in tracker.metrics
    assert list(tracker.summary)[-1] == "done" and tracker.summary["done"] is True
    assert tracker.summary["future_leakage/edges"] == 0.5
    assert tracker.summary["graph/edges"] == 2
    assert not any(k.startswith("test/") for k in tracker.summary)
    assert tracker.exit_code == 0
    saved = json.loads(
        (tmp_path / "013-demo" / cell(seed=7).run_key / "record.json").read_text()
    )
    assert saved == json.loads(json.dumps(record))
    assert saved["status"] == "finished" and saved["config"] == config
    stage, kind, base, params = fakes["views"][0]
    assert (stage.stage, kind, base) == (1, "sequences", "SASRec")
    assert params == {"similarity_weight": 0.1, "neighbour_mode": "query", "seed": 7}


def test_stage2_config_and_fixed_epochs(fakes, tmp_path):
    baseline = cell(
        variant="sasrec",
        params={"similarity_weight": 0.0},
        profile_spec=None,
        profile_inputs=None,
        stage=2,
        epochs=7,
        selection="s" * 64,
        n_cells_tuned=4,
        seed=42,
    )
    run.run_cell(baseline, runs_root=tmp_path, wandb_mode="disabled")
    tracker = fakes["runs"][0]
    config = tracker.kwargs["config"]
    assert set(config) == COMMON | {
        "selection_sha",
        "epochs",
        "n_cells_tuned",
    }
    assert config["n_cells_tuned"] == 4
    assert config["profile"] == "none" and config["graph_sha256"] is None
    assert "test/ndcg@10" in tracker.summary
    assert not any(k.startswith("valid/") for k in tracker.summary)
    assert fakes["views"][0][0].eval_split == "test"
    assert fakes["views"][0][3]["epochs"] == 7


def test_real_wandb_offline(fakes, tmp_path, monkeypatch):
    import importlib

    monkeypatch.delitem(sys.modules, "wandb")
    monkeypatch.setitem(sys.modules, "wandb", importlib.import_module("wandb"))
    monkeypatch.setenv("WANDB_SILENT", "true")
    monkeypatch.setenv("WANDB_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("WANDB_DATA_DIR", str(tmp_path / "data"))
    record = run.run_cell(cell(), runs_root=tmp_path, wandb_mode="offline")
    assert record["status"] == "finished" and record["wandb"]["id"]
    assert record["summary"]["done"] is True


def test_smoke_runs_one_epoch_with_job_type(fakes, tmp_path):
    run.run_cell(cell(job_type="smoke"), runs_root=tmp_path, wandb_mode="disabled")
    assert fakes["runs"][0].kwargs["job_type"] == "smoke"
    assert fakes["views"][0][3]["epochs"] == 1
    assert run.local_records("013-demo", tmp_path) == {}


@pytest.mark.parametrize("job_type", ["smoke", "explore"])
def test_only_train_runs_reach_stage2(fakes, tmp_path, job_type):
    with pytest.raises(ValueError, match="stage 1"):
        run.run_cell(cell(job_type=job_type, stage=2, epochs=3), runs_root=tmp_path)
    assert fakes["runs"] == []


def test_failure_is_recorded_and_previous_attempt_kept(fakes, tmp_path, monkeypatch):
    run.run_cell(cell(), runs_root=tmp_path, wandb_mode="disabled")

    def broken(*args, **kwargs):
        raise FloatingPointError("non-finite training loss")

    monkeypatch.setattr(run.engine, "fit", broken)
    with pytest.raises(FloatingPointError):
        run.run_cell(cell(), runs_root=tmp_path, wandb_mode="disabled")
    directory = tmp_path / "013-demo" / cell().run_key
    record = json.loads((directory / "record.json").read_text())
    assert record["status"] == "failed" and "non-finite" in record["error"]
    assert fakes["runs"][-1].exit_code == 1
    assert len(list(directory.glob("record-*.json"))) == 1
    assert run.local_records("013-demo", tmp_path)[cell().run_key]["status"] == "failed"


def test_split_must_match_the_cell_manifest(fakes, tmp_path):
    with pytest.raises(ValueError, match="manifest"):
        run.run_cell(cell(manifest_sha256="n" * 64), runs_root=tmp_path)


@pytest.mark.parametrize("fit_fails", [False, True])
def test_tracker_finish_failure_still_writes_the_record(
    fakes, tmp_path, monkeypatch, fit_fails
):
    def broken_finish(self, exit_code=0):
        raise ConnectionError("W&B unreachable")

    monkeypatch.setattr(FakeRun, "finish", broken_finish)
    if fit_fails:
        monkeypatch.setattr(run.engine, "fit", lambda *a, **k: 1 / 0)
    # The original error propagates; a finish failure alone fails the run.
    with pytest.raises(ZeroDivisionError if fit_fails else ConnectionError):
        run.run_cell(cell(), runs_root=tmp_path)
    path = tmp_path / "013-demo" / cell().run_key / "record.json"
    record = json.loads(path.read_text())
    assert record["status"] == "failed" and record["ended_at"]
    expected = "ZeroDivisionError" if fit_fails else "W&B finish failed"
    assert record["error"].startswith(expected)
    assert run.done_keys(run.local_records("013-demo", tmp_path)) == set()


@pytest.mark.parametrize(
    "state", [{"commit": "d" * 40, "dirty": False}, {"commit": "c" * 40, "dirty": True}]
)
def test_pinned_job_refuses_another_or_dirty_checkout(
    fakes, tmp_path, monkeypatch, state
):
    monkeypatch.setenv("RECSYSUP_COMMIT", "c" * 40)
    monkeypatch.setattr(run.provenance, "git_state", lambda root: state)
    with pytest.raises(RuntimeError, match="pins commit"):
        run.run_cell(cell(), runs_root=tmp_path)
    assert not (tmp_path / "013-demo").exists()  # refused before any record
    monkeypatch.setattr(
        run.provenance, "git_state", lambda root: {"commit": "c" * 40, "dirty": False}
    )
    assert run.run_cell(cell(), runs_root=tmp_path)["status"] == "finished"


def test_parameters_must_update(fakes, tmp_path, monkeypatch):
    fit = run.engine.fit

    def no_update(native, model, *args, **kwargs):
        result = fit(native, model, *args, **kwargs)
        with torch.no_grad():
            model.weight -= 1
        return result

    monkeypatch.setattr(run.engine, "fit", no_update)
    with pytest.raises(RuntimeError, match="never updated"):
        run.run_cell(cell(), runs_root=tmp_path, wandb_mode="disabled")


def test_slurm_requires_single_gpu(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(RuntimeError, match="exactly one GPU"):
        run.slurm_gpu()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert run.slurm_gpu() == "3"
    monkeypatch.delenv("SLURM_JOB_ID")
    assert run.slurm_gpu() is None


def test_local_index_done_keys(fakes, tmp_path):
    run.run_cell(cell(), runs_root=tmp_path, wandb_mode="disabled")
    assert run.done_keys(run.local_records("013-demo", tmp_path)) == {cell().run_key}
    assert run.local_records("other", tmp_path) == {}


def fake_run(
    key,
    state="finished",
    done=True,
    tags=(),
    run_id="r",
    job="train",
    created="2026-12-01T00:00:00Z",
):
    return SimpleNamespace(
        id=run_id,
        created_at=created,
        job_type=job,
        url=f"https://wandb/{run_id}",
        state=state,
        tags=list(tags),
        config={"run_key": key} if key else {},
        summary_metrics={"done": done, "valid/ndcg@10": 0.1} if done else {},
    )


def test_wandb_index_with_fake_api():
    class Api:
        def runs(self, path, filters):
            assert path == "recsysup" and filters == {"group": "013-demo"}
            # Oldest first, as the W&B API returns by default.
            return [
                fake_run("a", run_id="old", created="2026-12-01T00:00:00Z"),
                fake_run("a", run_id="new", created="2026-12-02T00:00:00Z"),
                fake_run(
                    "a", state="crashed", done=False, created="2026-12-03T00:00:00Z"
                ),
                fake_run("b", state="crashed", done=False),
                fake_run("c", state="running", done=False),
                fake_run("d", tags=["invalid"]),
                fake_run("e", tags=["legacy"]),
                fake_run("f", job="smoke"),
                fake_run("g", state="finished", done=False),
                fake_run("h", job="explore"),
                fake_run(None),
            ]

    records = run.wandb_records("013-demo", api=Api())
    assert {k: r["status"] for k, r in records.items()} == {
        "a": "done",
        "b": "failed",
        "c": "running",
        "g": "failed",
    }
    assert records["a"]["wandb"]["id"] == "new"
    assert run.done_keys(records) == {"a"}


def test_wandb_index_ignores_api_order():
    runs = [
        fake_run("a", run_id="old", created="2026-12-01T00:00:00Z"),
        fake_run("a", run_id="new", created="2026-12-02T00:00:00Z"),
        fake_run("b", state="crashed", done=False, created="2026-12-01T00:00:00Z"),
        fake_run("b", state="running", done=False, created="2026-12-02T00:00:00Z"),
        fake_run("c", state="running", done=False, created="2026-12-01T00:00:00Z"),
        fake_run("c", state="crashed", done=False, created="2026-12-02T00:00:00Z"),
    ]
    for order in (runs, runs[::-1]):

        class Api:
            def runs(self, path, filters, order=order):
                return order

        records = run.wandb_records("013-demo", api=Api())
        assert records["a"]["wandb"]["id"] == "new"
        assert records["b"]["status"] == "running"
        assert records["c"]["status"] == "running"  # running beats failed


def test_offline_records_are_local(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYSUP_RUNS", str(tmp_path))
    monkeypatch.setattr(run, "wandb_records", lambda experiment: 1 / 0)
    assert run.records("013-demo", "offline") == {}


def synthetic_split() -> Split:
    import random

    rng = random.Random(3)
    train, valid, test = [], [], []
    for user in range(16):
        items = rng.sample(range(20), 7)
        rows = [
            Row(f"u{user:02d}", f"i{item:02d}", t, f"{user}-{t}")
            for t, item in enumerate(items)
        ]
        train += rows[:-2]
        valid.append(rows[-2])
        test.append(rows[-1])
    return Split("synthetic", "m" * 64, tuple(train), tuple(valid), tuple(test))


SMALL = {
    "mf": {"embedding_size": 8},
    "lightgcn": {"embedding_size": 8, "n_layers": 1},
    "sasrec": {"n_layers": 1, "n_heads": 2, "hidden_size": 8, "inner_size": 16},
    "gru4rec": {"embedding_size": 8, "hidden_size": 8},
}


@pytest.mark.parametrize("weight", [0.0, 0.1])
@pytest.mark.parametrize("method", list(SMALL))
def test_end_to_end_both_stages(method, weight, tmp_path, monkeypatch):
    """Real views, models, engine and W&B (disabled) on tiny synthetic data."""
    split = synthetic_split()
    monkeypatch.setattr(run, "load_split", lambda name: split)
    monkeypatch.setitem(run.DATASETS, "synthetic", None)
    users = np.array(sorted({r.user for r in split.train}))
    ring = Graph(
        users,
        ((np.arange(len(users)) + 1) % len(users))[:, None],
        np.ones((len(users), 1), dtype=np.float32),
        {
            "graph_hash": "g",
            "source": None,
            "stats": {"edges": len(users)},
            "future_leakage": {},
        },
    )
    monkeypatch.setattr(run, "build_graph", lambda *a, **k: ring)
    params = {
        **SMALL[method],
        "similarity_weight": weight,
        "epochs": 3,
        "train_batch_size": 16,
        "eval_batch_size": 4096,
        "use_gpu": False,
        "MAX_ITEM_LIST_LENGTH": 4,
    }
    if method in ("sasrec", "gru4rec") and weight:
        params["neighbour_mode"] = "query"
    variant, profile = (f"{method}+ring", {"x": 1}) if weight else (method, None)
    stage1 = Cell("e2e", method, variant, "synthetic", "m" * 64, params, profile, None)
    record = run.run_cell(stage1, runs_root=tmp_path, wandb_mode="disabled")
    summary = record["summary"]
    assert record["status"] == "finished" and summary["done"] is True
    config = record["config"]
    assert config["hparams.similarity_weight"] == weight
    assert config["hparams.epochs"] == 3
    assert not any(key.startswith("params.") for key in config)
    assert 1 <= summary["best_epoch"] <= summary["epochs_completed"] <= 3
    metrics = ("ndcg", "recall", "hitrate", "mrr")
    assert {k for k in summary if k.startswith(("valid/", "test/"))} == {
        f"valid/{m}@{k}" for m in metrics for k in PROTOCOL["topk"]
    }
    log = tmp_path / "e2e" / stage1.run_key / "epochs.jsonl"
    history = [json.loads(line) for line in log.read_text().splitlines()]
    assert set(history[0]) == {
        "epoch",
        "train/loss",
        "train/base_loss",
        "train/profile_loss",
        "valid/ndcg@10",
    }
    assert not (tmp_path / "e2e" / stage1.run_key / "valid-topk.jsonl").exists()
    stage2 = replace(stage1, stage=2, seed=7, epochs=2, selection="s")
    record = run.run_cell(stage2, runs_root=tmp_path, wandb_mode="disabled")
    summary = record["summary"]
    assert summary["epochs_completed"] == summary["best_epoch"] == 2
    assert "test/ndcg@10" in summary
    assert not any(k.startswith("valid/") for k in summary)
    topk_path = tmp_path / "e2e" / stage2.run_key / "test-topk.jsonl"
    assert topk_path.exists()
    exported = [json.loads(line) for line in topk_path.read_text().splitlines()]
    assert len(exported) == len(users)
    for m in metrics:
        for k in PROTOCOL["topk"]:
            mean_val = np.mean([row["metrics"][f"{m}@{k}"] for row in exported])
            assert abs(mean_val - summary[f"test/{m}@{k}"]) < 1e-9


@pytest.mark.parametrize("method", ["sasrec", "gru4rec"])
def test_end_to_end_query_mean_both_stages(method, tmp_path, monkeypatch):
    split = synthetic_split()
    monkeypatch.setattr(run, "load_split", lambda name: split)
    monkeypatch.setitem(run.DATASETS, "synthetic", None)
    users = np.array(sorted({r.user for r in split.train}))
    ring = Graph(
        users,
        ((np.arange(len(users)) + 1) % len(users))[:, None],
        np.ones((len(users), 1), dtype=np.float32),
        {
            "graph_hash": "g",
            "source": None,
            "stats": {"edges": len(users)},
            "future_leakage": {},
        },
    )
    monkeypatch.setattr(run, "build_graph", lambda *a, **k: ring)
    params = {
        **SMALL[method],
        "similarity_weight": 0.1,
        "neighbour_mode": "query-mean",
        "epochs": 2,
        "train_batch_size": 16,
        "eval_batch_size": 4096,
        "use_gpu": False,
        "MAX_ITEM_LIST_LENGTH": 4,
    }
    stage1 = Cell(
        "e2e",
        method,
        f"{method}-query-mean+ring",
        "synthetic",
        "m" * 64,
        params,
        {"x": 1},
        None,
    )
    r1 = run.run_cell(stage1, runs_root=tmp_path, wandb_mode="disabled")
    assert r1["status"] == "finished" and r1["summary"]["done"] is True
    stage2 = replace(stage1, stage=2, seed=7, epochs=2, selection="s")
    r2 = run.run_cell(stage2, runs_root=tmp_path, wandb_mode="disabled")
    assert r2["status"] == "finished" and r2["summary"]["done"] is True
    assert (tmp_path / "e2e" / stage2.run_key / "test-topk.jsonl").exists()
