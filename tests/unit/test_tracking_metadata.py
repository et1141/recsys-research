"""W&B comparison metadata without cloud access or model training."""

import json
from types import SimpleNamespace

import pytest

from recsysup.training import run
from recsysup.training.config import ModelConfig, RunConfig, config_hash, resolve_config


@pytest.mark.parametrize(
    ("model", "family"),
    [
        ("BPR", "mf"),
        ("ProfileBPR", "mf"),
        ("LightGCN", "lightgcn"),
        ("ProfileLightGCN", "lightgcn"),
        ("SASRec", "sasrec"),
    ],
)
def test_method_keeps_profile_and_baseline_in_one_family(model, family):
    assert run._method(model) == family


def test_input_identity_ignores_json_layout_but_detects_changed_split_file(tmp_path):
    path = tmp_path / "data-identity.json"
    assert run._data_identity_hash(tmp_path) is None
    path.write_text('{"train.inter":"aaa", "test.inter":"bbb"}', encoding="utf-8")
    expected = run._data_identity_hash(tmp_path)
    path.write_text('{"test.inter": "bbb",\n"train.inter": "aaa"}', encoding="utf-8")
    assert run._data_identity_hash(tmp_path) == expected
    path.write_text('{"test.inter":"ccc","train.inter":"aaa"}', encoding="utf-8")
    assert run._data_identity_hash(tmp_path) != expected


@pytest.fixture
def tracked_run(tmp_path, monkeypatch):
    config = RunConfig(
        "000-tracking-fixture",
        "profile",
        42,
        "fixture",
        "1",
        "data/fixture",
        "full-ranking",
        "1",
        ModelConfig("ProfileBPR"),
    )
    tracker = SimpleNamespace(config={}, summary={}, log=lambda metrics: None)
    capture = {}

    def init(**kwargs):
        capture.update(kwargs)
        tracker.config.update(kwargs["config"])
        return tracker

    tracker.finish = lambda **kwargs: capture.update(finish=kwargs)
    monkeypatch.setattr(run.wandb, "init", init)
    monkeypatch.setattr(run, "resolve_model", lambda name: object)
    monkeypatch.setattr(
        run.provenance, "git_state", lambda root: {"commit": "a" * 40, "dirty": True}
    )
    monkeypatch.setattr(run.provenance, "environment", lambda root: {})

    def execute():
        return run.execute_run(
            config,
            root=tmp_path,
            experiments_dir=tmp_path,
            mode="development",
            wandb_mode="disabled",
            command=["test"],
        )

    return config, tracker, capture, execute


def test_success_mirrors_filter_fields_and_final_metrics(tracked_run, monkeypatch):
    config, tracker, capture, execute = tracked_run
    metrics = {"valid/ndcg@10": 0.2, "test/ndcg@10": 0.15}

    def train(config, root, run_dir):
        assert tracker.summary["review_status"] == "pending"
        (run_dir / "data-identity.json").write_text(
            '{"fixture.train.inter":"aaa"}', encoding="utf-8"
        )
        return metrics

    monkeypatch.setattr(run, "train_recbole", train)
    run_dir = execute()
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    expected = {
        "tracking_schema_version": 1,
        "method": "mf",
        "model_class": "ProfileBPR",
        "git_commit": "a" * 40,
        "git_dirty": True,
        "data_identity_sha256": run._data_identity_hash(run_dir),
    }
    for key, value in expected.items():
        assert manifest[key] == tracker.config[key] == value
    assert capture["name"] == "000-profile-s42-a1"
    assert capture["tags"] == ["dev"]
    assert tracker.config["config_hash"] == config_hash(resolve_config(config))
    assert tracker.summary == {"review_status": "pending", **metrics}
    assert manifest["status"] == "finished"
    assert capture["finish"] == {"exit_code": 0}


def test_failed_training_retains_pending_review_and_no_data_identity(
    tracked_run, monkeypatch
):
    _, tracker, capture, execute = tracked_run

    def fail(*args):
        assert tracker.summary["review_status"] == "pending"
        raise FileNotFoundError("missing inputs")

    monkeypatch.setattr(run, "train_recbole", fail)
    with pytest.raises(FileNotFoundError, match="missing inputs"):
        execute()
    manifest = json.loads((capture["dir"] / "run.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["review_status"] == tracker.summary["review_status"] == "pending"
    assert "data_identity_sha256" not in tracker.config
    assert "data_identity_sha256" not in manifest
    assert capture["finish"] == {"exit_code": 1}
