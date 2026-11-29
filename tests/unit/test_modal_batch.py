"""CPU-only regression checks for the detached tuning orchestration."""

import ast
import json
import math
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest


@pytest.fixture
def batch(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts/modal_batch.py"
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    for node in functions:
        node.decorator_list = []
    namespace = {
        "json": json,
        "math": math,
        "re": re,
        "subprocess": subprocess,
        "SOURCE_RUN": "a209efd3",
        "PROFILE_SHA": "profile-sha",
        "EXPERIMENT": "002-pemf-cd-text-similarity",
    }
    exec(  # noqa: S102 - isolate local orchestration from Modal and GPU imports
        compile(
            ast.Module(body=cast(list[ast.stmt], functions), type_ignores=[]),
            str(path),
            "exec",
        ),
        namespace,
    )
    ranking = ModuleType("recsysup.training.ranking")
    vars(ranking)["BPRSettings"] = SimpleNamespace(__dataclass_fields__={"seed": None})
    runner = ModuleType("recsysup.training.ranking_run")
    vars(runner)["TUNING_PROTOCOL"] = "amazon-instruments-v4-recbole-tuning-draft"
    monkeypatch.setitem(sys.modules, ranking.__name__, ranking)
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    return namespace


def artifact(batch, root, run_id="11111111", weight=0.01, **changes):
    config = {
        "protocol_id": "amazon-instruments-v4-recbole-tuning-draft",
        "protocol_version": "4-recbole-tuning-draft",
        "training_engine": "recbole",
        "evaluation_protocol": "recbole-full-sort-v1",
        "validation_only": True,
        "pilot": False,
        "variant": "mf-text",
        "experiment_id": batch["EXPERIMENT"],
        "profile_source_run": batch["SOURCE_RUN"],
        "profile_source_sha256": "profile-sha",
        "similarity_weight": weight,
        "seed": 0,
        "split_identity": {"train": "abc"},
        "dataset_id": "instruments",
        "dataset_version": "v1",
        "profile_source_config_hash": "c",
        "profile_recipe_sha256": "r",
        "config_hash": "h",
        "learning_rate": 0.001,
    }
    config.update(changes)
    record = dict(
        config,
        run_id=run_id,
        status="finished",
        exit_code=0,
        git={"commit": "active", "dirty": False},
        manifest_sha256="data",
    )
    directory = (
        root / "research/experiments" / batch["EXPERIMENT"] / "artifacts" / run_id
    )
    directory.mkdir(parents=True)
    for name, value in [
        ("config", config),
        ("run", record),
        ("ranking", {"metrics": {"valid/ndcg@10": 0.2}}),
    ]:
        (directory / f"{name}.json").write_text(json.dumps(value))
    return directory


def test_three_fresh_validation_runs_before_test(batch, tmp_path):
    events = []

    @contextmanager
    def workspace(*args):
        yield tmp_path, tmp_path, {}

    def train(root, directory, run_id, variant, extra):
        events.append(("train", extra))
        artifact(batch, root, run_id, float(extra[1]))

    batch.update(
        workspace=workspace,
        train=train,
        volume=SimpleNamespace(commit=lambda: events.append(("commit",))),
        selected_test=lambda root, winner: events.append(("test", winner["run_id"])),
    )
    ids = ["11111111", "22222222", "33333333"]
    result = batch["tuning_job"]("active", "batch", ids)
    assert [event[1] for event in events if event[0] == "train"] == [
        ["--similarity-weight", str(weight), "--validation-only"]
        for weight in (0.01, 0.003, 0.03)
    ]
    assert result["winner"]["run_id"] == ids[0]
    assert events[-2:] == [("commit",), ("test", ids[0])]
    assert (
        json.loads((tmp_path / "selection.json").read_text())["winner"]
        == result["winner"]
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"protocol_id": "amazon-instruments-v2-draft"},
        {"protocol_version": "old"},
        {"training_engine": "custom"},
        {"evaluation_protocol": "legacy"},
        {"validation_only": False},
    ],
)
def test_rejects_legacy_protocol_before_comparison(batch, tmp_path, changes):
    artifact(batch, tmp_path, **changes)
    with pytest.raises(ValueError):
        batch["tuning_candidate"](tmp_path, "11111111", 0.01, "active")


@pytest.mark.parametrize(
    "change", ["split_identity", "learning_rate", "seed", "profile_recipe_sha256"]
)
def test_rejects_mixed_identity_even_with_better_score(batch, tmp_path, change):
    candidates = []
    for run_id, weight in zip(
        ["11111111", "22222222", "33333333"], [0.01, 0.003, 0.03], strict=False
    ):
        artifact(batch, tmp_path, run_id, weight)
        candidates.append(batch["tuning_candidate"](tmp_path, run_id, weight, "active"))
    candidates[-1]["identity"][change] = "different"
    candidates[-1]["validation_ndcg10"] = 0.99
    with pytest.raises(ValueError):
        batch["choose"](candidates)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), True, "0.8"])
def test_invalid_scores_fail_closed(batch, tmp_path, score):
    directory = artifact(batch, tmp_path)
    (directory / "ranking.json").write_text(
        json.dumps({"metrics": {"valid/ndcg@10": score}})
    )
    with pytest.raises(ValueError):
        batch["tuning_candidate"](tmp_path, "11111111", 0.01, "active")


def test_historical_source_cannot_reach_test(batch, tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "active")
    with pytest.raises(ValueError, match="fresh run ID"):
        batch["selected_test"](
            tmp_path, {"run_id": batch["SOURCE_RUN"], "similarity_weight": 0.01}
        )


@pytest.mark.parametrize(
    "ids",
    [["11111111"] * 3, ["11111111", "22222222"], ["a209efd3", "22222222", "33333333"]],
)
def test_bad_trial_ids_rejected_before_workspace(batch, ids):
    with pytest.raises(ValueError):
        batch["tuning_job"]("active", "batch", ids)


def test_submit_allocates_five_ids(batch, tmp_path, monkeypatch):
    tokens = iter(
        ["bbbbbbbb", "11111111", "22222222", "33333333", "44444444", "55555555"]
    )
    calls = []
    batch.update(
        Path=Path,
        ROOT=tmp_path,
        APP_NAME="app",
        secrets=SimpleNamespace(token_hex=lambda n: next(tokens)),
        datetime=__import__("datetime").datetime,
        UTC=__import__("datetime").UTC,
        modal=SimpleNamespace(
            Function=SimpleNamespace(
                from_name=lambda app, name: SimpleNamespace(
                    spawn=lambda *args: (
                        calls.append((name, args)) or SimpleNamespace(object_id="call")
                    )
                )
            )
        ),
    )
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda args, **kw: "active" if args[1] == "rev-parse" else "",
    )
    manifest = tmp_path / "manifest.json"
    batch["submit"](manifest)
    assert len(json.loads(manifest.read_text())["run_ids"]) == 5
    assert calls[-1][0] == "tuning_job"
    assert calls[-1][1][-1] == ["33333333", "44444444", "55555555"]


@pytest.mark.parametrize(
    "mutation", ["test-metrics", "commit", "record-protocol", "missing-config"]
)
def test_artifact_gate_fails_closed(batch, tmp_path, mutation):
    directory = artifact(batch, tmp_path)
    if mutation == "test-metrics":
        path = directory / "ranking.json"
        value = json.loads(path.read_text())
        value["metrics"]["test/ndcg@10"] = 0.9
    elif mutation == "missing-config":
        path = directory / "config.json"
        value = json.loads(path.read_text())
        del value["split_identity"]
    else:
        path = directory / "run.json"
        value = json.loads(path.read_text())
        if mutation == "commit":
            value["git"]["commit"] = "old-source"
        else:
            value["protocol_id"] = "legacy"
    path.write_text(json.dumps(value))
    with pytest.raises((ValueError, KeyError)):
        batch["tuning_candidate"](tmp_path, "11111111", 0.01, "active")


def test_selected_artifact_revalidated_before_test(batch, tmp_path, monkeypatch):
    directory = artifact(batch, tmp_path)
    winner = batch["tuning_candidate"](tmp_path, "11111111", 0.01, "active")
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    config["learning_rate"] = 0.1
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "active")
    with pytest.raises(ValueError, match="changed after validation selection"):
        batch["selected_test"](tmp_path, winner)


@pytest.mark.parametrize("dirty", [None, "untracked", "tracked"])
def test_workspace_ignores_only_exact_volume_links(batch, tmp_path, dirty):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    source = tmp_path / "source.py"
    source.write_text("original\n")
    subprocess.run(["git", "add", "source.py"], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ],
        cwd=tmp_path,
        check=True,
    )
    # Files match the same no-trailing-slash exclusion as operational symlinks;
    # this keeps the check independent of Windows symlink privileges.
    paths = [
        "data",
        "research/experiments/001-pemf-cd-reproduction/artifacts",
        "research/experiments/002-pemf-cd-text-similarity/artifacts",
    ]
    for name in paths:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("volume link stand-in")
    if dirty == "untracked":
        (
            tmp_path / "research/experiments/002-pemf-cd-text-similarity/source.py"
        ).write_text("new")
    elif dirty == "tracked":
        source.write_text("changed\n")
    if dirty:
        with pytest.raises(ValueError, match="source is dirty"):
            batch["check_workspace_source"](tmp_path)
    else:
        batch["check_workspace_source"](tmp_path)
    matches = subprocess.check_output(
        [
            "git",
            "check-ignore",
            *paths,
            "source.py",
            "research/experiments/002-pemf-cd-text-similarity/source.py",
        ],
        cwd=tmp_path,
        text=True,
    ).splitlines()
    assert matches == paths
    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        cwd=tmp_path,
        text=True,
    )
    assert bool(status.strip()) == bool(dirty)
