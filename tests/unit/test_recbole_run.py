"""Native CLI configuration, profile alignment and custom data checks."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from recsysup.training import recbole_run, run
from recsysup.training.config import ModelConfig, RunConfig


def test_cli_routes_native_yaml_through_tracked_execute_run(tmp_path, monkeypatch):
    root = Path(__file__).parents[2]
    yaml = tmp_path / "native.yaml"
    yaml.write_text(
        "dataset: synthetic_ranking\n"
        "data_path: tests/fixtures\n"
        "seed: 3\n"
        "train_neg_sample_args: null\n",
        encoding="utf-8",
    )
    captured = {}

    def execute(config, **kwargs):
        captured.update(config=config, **kwargs)
        return tmp_path / "run"

    monkeypatch.chdir(root)
    monkeypatch.setattr(run, "execute_run", execute)
    assert (
        recbole_run.main(
            [
                "--model",
                "BPR",
                "--config",
                str(yaml),
                "--experiment",
                "000-synthetic-fixture",
                "--variant",
                "bpr",
                "--protocol",
                "synthetic-fixture",
                "--protocol-version",
                "2",
                "--dataset-version",
                "1",
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert captured["config"].model.name == "BPR"
    assert captured["config"].model.params["train_neg_sample_args"] is None
    assert captured["config"].seed == 3
    assert captured["wandb_mode"] == "disabled"
    assert captured["mode"] == "development"


def test_retired_csv_model_fails_explicitly():
    with pytest.raises(ValueError, match="retired CSV"):
        recbole_run.resolve_model("global-mean")


def test_profile_graph_requires_matching_native_tokens(tmp_path):
    graph = tmp_path / "graph.npz"
    np.savez(
        graph,
        indices=np.zeros((2, 1)),
        weights=np.zeros((2, 1)),
        user_tokens=["[PAD]", "other"],
    )
    dataset = SimpleNamespace(field2id_token={"user_id": np.array(["[PAD]", "a"])})
    native = {"profile_neighbours": str(graph), "USER_ID_FIELD": "user_id"}
    with pytest.raises(ValueError, match="user_tokens differ"):
        recbole_run._load_neighbours(None, native, tmp_path, dataset, tmp_path)


def test_custom_local_dataset_preserves_added_profile_features(
    ranking_data, tmp_path, monkeypatch
):
    """User-provided datasets and profile fields need no built-in dataset entry."""
    (ranking_data / "fixture.user").write_text(
        "user_id:token\tprofile:float_seq\na\t0.2 0.8\nb\t0.9 0.1\n",
        encoding="utf-8",
    )
    output = tmp_path / "custom-output"
    output.mkdir()
    params = {
        "use_gpu": False,
        "benchmark_filename": ["train", "valid", "test"],
        "load_col": {"inter": ["user_id", "item_id"], "user": ["user_id", "profile"]},
        "filter_inter_by_user_or_item": False,
        "metrics": ["NDCG"],
        "topk": [10],
        "valid_metric": "NDCG@10",
        "eval_args": {"mode": "full", "order": "TO", "group_by": "user"},
    }
    config = RunConfig(
        "000-synthetic-fixture",
        "custom-profiles",
        0,
        "fixture",
        "1",
        "fixture",
        "custom-fixture",
        "1",
        ModelConfig("BPR", params),
    )

    def inspect(native, model, train, valid, test, run_dir):
        features = train.dataset.get_user_feature()
        for user, expected in (("a", [0.2, 0.8]), ("b", [0.9, 0.1])):
            index = train.dataset.token2id("user_id", user)
            np.testing.assert_allclose(features["profile"][index].numpy(), expected)
        return {"custom-profiles": 1.0}

    monkeypatch.setattr(recbole_run, "_fit", inspect)
    assert recbole_run.train_recbole(config, tmp_path, output) == {
        "custom-profiles": 1.0
    }
