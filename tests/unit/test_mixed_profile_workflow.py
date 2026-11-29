"""Check TRAIN evidence boundaries and Slurm device selection for experiment 011."""

import importlib.util
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest


def load_script(name):
    path = (
        Path(__file__).parents[2]
        / "research/experiments/011-mixed-profiles"
        / (name + ".py")
    )
    spec = importlib.util.spec_from_file_location("experiment_011_" + name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = load_script("prepare")
run = load_script("run")
aggregate_text = prepare.aggregate_text
unit_average = prepare.unit_average
validate_distribution = prepare.validate_distribution
read_splits = prepare.read_splits
sha256 = prepare.sha256
effective_device = run.effective_device


def test_registered_pairwise_model_uses_bpr_defaults_and_loads_graph(
    ranking_data, tmp_path, monkeypatch
):
    from recsysup.models.profile import PairwiseProfileBPR
    from recsysup.training import recbole_run
    from recsysup.training.config import ModelConfig, RunConfig

    graph = tmp_path / "graph.npz"
    np.savez(
        graph,
        indices=np.array([[0], [2], [1]]),
        weights=np.array([[0], [1], [1]], dtype=np.float32),
        user_tokens=["[PAD]", "a", "b"],
    )
    params = {
        "use_gpu": False,
        "benchmark_filename": ["train", "valid", "test"],
        "load_col": {"inter": ["user_id", "item_id"]},
        "filter_inter_by_user_or_item": False,
        "l2": 0.0001,
        "similarity_weight": 0.01,
        "profile_neighbours": str(graph),
    }
    config = RunConfig(
        "011-mixed-profiles",
        "pairwise",
        0,
        "fixture",
        "1",
        str(ranking_data),
        "mixed-profile-development",
        "1",
        ModelConfig("PairwiseProfileBPR", params),
    )
    output = tmp_path / "output"
    output.mkdir()

    def inspect(native, model, train, valid, test, run_dir):
        assert type(model) is PairwiseProfileBPR
        assert native["embedding_size"] == 64
        assert model.profile_weight == pytest.approx(0.01)
        np.testing.assert_array_equal(model.neighbour_indices.numpy(), [[0], [2], [1]])
        return {"graph_loaded": 1.0}

    monkeypatch.setattr(recbole_run, "_fit", inspect)
    assert recbole_run.train_recbole(config, tmp_path, output) == {"graph_loaded": 1.0}


FEATURES = [
    {
        "id": "a",
        "version": 1,
        "type": "score",
        "categories": ["0", "1"],
        "unknown_index": -1,
    },
    {
        "id": "b",
        "version": 1,
        "type": "choice",
        "categories": ["known", "unknown"],
        "unknown_index": 1,
    },
]


def answer(kind, p):
    return json.dumps({"type": kind, "probabilities": p})


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.executescript(
            "CREATE TABLE windows(id INTEGER,text_hash TEXT,recipe_id TEXT,start INTEGER,end INTEGER); CREATE TABLE answers(window_id INTEGER,feature_id TEXT,feature_version INTEGER,value TEXT);"
        )

    def add(self, i, start, end, score, known):
        self.db.execute(
            "INSERT INTO windows VALUES(?,?,?,?,?)", (i, "h", "recipe", start, end)
        )
        self.db.executemany(
            "INSERT INTO answers VALUES(?,?,?,?)",
            [
                (i, "a", 1, answer("score", {"0": score, "1": 1 - score})),
                (i, "b", 1, answer("choice", {"known": known, "unknown": 1 - known})),
            ],
        )

    def test_equal_window_then_equal_unit_weight(self):
        self.add(1, 0, 1, 1, 0.2)
        self.add(2, 2, 8, 0, 0.8)
        profile, windows = aggregate_text(self.db, "h", "x yyyyyy", FEATURES, "recipe")
        np.testing.assert_allclose(profile, [[0.5, 0.5], [0.5, 0.5]])
        self.assertEqual(windows, 2)
        result, units = unit_average(
            [profile, profile, np.array([[1, 0], [0, 1]])], ["same", "same", "other"]
        )
        np.testing.assert_allclose(result, [[0.75, 0.25], [0.25, 0.75]])
        self.assertEqual(units, 2)

    def test_missing_feature_fails(self):
        self.add(1, 0, 1, 1, 0)
        self.db.execute("DELETE FROM answers WHERE feature_id='b'")
        with self.assertRaisesRegex(ValueError, "incomplete TRAIN window"):
            aggregate_text(self.db, "h", "x", FEATURES, "recipe")

    def test_missing_text_fails(self):
        with self.assertRaisesRegex(ValueError, "missing TRAIN extraction"):
            aggregate_text(self.db, "heldout", "x", FEATURES, "recipe")

    def test_uncovered_text_and_overlap_fail(self):
        self.add(1, 0, 1, 1, 0)
        with self.assertRaisesRegex(ValueError, "trailing"):
            aggregate_text(self.db, "h", "xy", FEATURES, "recipe")
        self.add(2, 0, 2, 0, 1)
        with self.assertRaisesRegex(ValueError, "overlap"):
            aggregate_text(self.db, "h", "xy", FEATURES, "recipe")

    def test_split_interaction_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"outputs": {}, "splits": {}}
            for name in ("train", "valid", "test"):
                path = root / ("sample." + name + ".inter")
                path.write_text(
                    "user_id:token\titem_id:token\ttimestamp:float\nuser\titem\t1\n"
                )
                manifest["outputs"][path.name] = sha256(path)
                manifest["splits"][name] = {"interactions": 1}
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "split interaction leakage"):
                read_splits(root)

    def test_invalid_probabilities_fail(self):
        with self.assertRaisesRegex(ValueError, "sum to one"):
            validate_distribution(answer("score", {"0": 0.1, "1": 0.1}), FEATURES[0])

    def test_heldout_recipe_answers_cannot_enter_train_profile(self):
        self.add(1, 0, 1, 1, 0)
        self.db.execute("INSERT INTO windows VALUES(2,'h','heldout-recipe',0,1)")
        self.db.execute(
            "INSERT INTO answers VALUES(2,'a',1,?)",
            (answer("score", {"0": 0, "1": 1}),),
        )
        p, n = aggregate_text(self.db, "h", "x", FEATURES, "recipe")
        self.assertEqual(n, 1)
        np.testing.assert_allclose(p, [[1, 0], [0, 1]])


class DeviceTests(unittest.TestCase):
    def test_slurm_physical_gpu_mask_survives_actual_recbole_config(self):
        from recsysup.recbole_compat import apply_numpy2_compat

        apply_numpy2_compat()
        from recbole.config import Config

        with patch.dict(
            os.environ, {"SLURM_JOB_ID": "test", "CUDA_VISIBLE_DEVICES": "1"}
        ):
            device, mask = effective_device("cuda:0", os.environ)
            config = Config(
                model="BPR",
                dataset="ml-100k",
                config_dict={"gpu_id": device.split(":")[-1], "use_gpu": True},
            )
            self.assertEqual(mask, "1")
            self.assertEqual(config["gpu_id"], "1")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "1")

    def test_slurm_rejects_missing_or_multiple_gpu_assignments(self):
        for mask in ("", "-1", "0,1"):
            with self.assertRaises(ValueError):
                effective_device(
                    "cuda:0", {"SLURM_JOB_ID": "test", "CUDA_VISIBLE_DEVICES": mask}
                )
        self.assertEqual(effective_device("cpu", {}), ("cpu", None))
        self.assertEqual(effective_device("cuda:0", {}), ("cuda:0", None))
        self.assertEqual(
            effective_device(
                "cuda:0",
                {"SLURM_JOB_ID": "test", "CUDA_VISIBLE_DEVICES": "GPU-example"},
            ),
            ("cuda:GPU-example", "GPU-example"),
        )
