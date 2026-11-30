"""Check the treatment grid and held-out boundary of experiment 012."""

import json
import runpy
from pathlib import Path

import pytest
import yaml


def test_exp012_has_exact_fixed_grid_without_test_evaluation(tmp_path):
    script = (
        Path(__file__).parents[2]
        / "research/experiments/012-lightgcn-profile-loss/cluster/plan.py"
    )
    plan = runpy.run_path(str(script))
    graph = tmp_path / "fixed-graph.npz"
    graph.write_bytes(b"fixed graph bytes")
    output = tmp_path / "012"
    plan["main"](output, graph)
    rows = (output / "runs.tsv").read_text().splitlines()
    assert len(rows) == 11
    treatments = set()
    names = set()
    baseline_count = 0
    for line in rows:
        model, variant, path = line.split("\t")
        assert model == "ProfileLightGCN"
        assert variant not in names
        names.add(variant)
        config = yaml.safe_load(Path(path).read_text())
        assert config["evaluate_test"] is False
        assert config["seed"] == 0
        assert config["reg_weight"] == 0.0002
        assert config["n_layers"] == 3
        assert config["embedding_size"] == 64
        if config["similarity_weight"]:
            assert config["profile_neighbours"] == str(graph.resolve())
            treatments.add(
                (
                    config["profile_loss_type"],
                    config["profile_embedding_level"],
                    config["similarity_weight"],
                )
            )
        else:
            baseline_count += 1
    assert baseline_count == 1
    expected = {
        (loss, level, weight)
        for loss, level in [
            ("mean", "final"),
            ("mean", "initial"),
            ("pairwise_l2", "final"),
            ("pairwise_l2", "initial"),
            ("pairwise_cosine", "final"),
        ]
        for weight in (0.001, 0.01)
    }
    assert treatments == expected
    assert json.loads((output / "plan.json").read_text())["runs"] == 11
    with pytest.raises(FileExistsError):
        plan["main"](output, graph)
