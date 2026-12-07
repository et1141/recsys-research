import json
import shlex
import subprocess
import sys

import pytest

from recsysup import cli, run
from recsysup import spec as spec_module
from recsysup.run import write_json
from recsysup.spec import SpecError, load_spec

SPEC = """
dataset = "toy-l2o-v1"
seeds = 2
[[arm]]
method = "mf"
params = { learning_rate = [0.001, 0.01], similarity_weight = [0, 0.1] }
profile = ["text"]
"""


@pytest.fixture
def env(tmp_path, monkeypatch, toy_datasets):
    registry = tmp_path / "profiles.toml"
    registry.write_text('[text]\nsource = "minilm"\n', encoding="utf-8")
    monkeypatch.setattr(spec_module, "PROFILES", registry)
    monkeypatch.setattr(spec_module, "parse_profile", lambda name, raw: dict(raw))
    monkeypatch.setenv("RECSYSUP_RUNS", str(tmp_path / "runs"))
    path = tmp_path / "013-demo" / "spec.toml"
    path.parent.mkdir()
    path.write_text(SPEC, encoding="utf-8")
    # Tests pass --wandb explicitly; the default (online) must never be reached.
    monkeypatch.setattr(run, "wandb_records", lambda *a, **k: 1 / 0)
    calls = []
    monkeypatch.setattr(
        run,
        "run_cell",
        lambda cell, **kwargs: calls.append((cell, kwargs)) or {"summary": {}},
    )
    return path, calls


def done(path, cell):
    write_json(
        path / cell.experiment / cell.run_key / "record.json",
        {
            "run_key": cell.run_key,
            "job_type": "train",
            "status": "finished",
            "config": {},
            "summary": {"done": True},
        },
    )


def test_wandb_defaults_to_online():
    parser = cli.build_parser()
    for argv in (
        ["exp", "run", "s.toml"],
        ["train", "--method", "mf", "--dataset", "d"],
    ):
        assert parser.parse_args(argv).wandb == "online"


def test_no_command_prints_help(capsys):
    assert cli.main([]) == 0
    assert "usage: recsysup" in capsys.readouterr().out


def test_module_entry_point_and_removed_train_config():
    result = subprocess.run(
        [sys.executable, "-m", "recsysup", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "usage: recsysup" in result.stdout
    assert "train-config" not in result.stdout
    with pytest.raises(SystemExit):
        cli.main(["train-config", "x.toml"])


def test_plan_lists_cells_with_state(env, tmp_path, capsys):
    path, _ = env
    first = load_spec(path).stage1_cells()[0]
    done(tmp_path / "runs", first)
    assert cli.main(["exp", "plan", str(path), "--wandb", "disabled"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 8 + 1  # 4 cells x 2 seeds, then the totals
    assert lines[0].split("\t")[:4] == ["mf", first.cell_id[:6], "s0", "done"]
    assert "profile=none" in lines[0]
    assert lines[-1] == "stage 1: 8 runs, 4 cells: done 1, missing 7"


def test_run_only_and_smoke(env, tmp_path, capsys):
    path, _ = env
    cells = load_spec(path).stage1_cells()
    done(tmp_path / "runs", cells[0])
    args = ["exp", "run", str(path), "--dry-run", "--wandb", "disabled"]
    args += ["--only", "variant=mf"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "3 pending of 4 runs"
    assert all("--key" in line and "--smoke" not in line for line in out[:-1])
    assert cli.main([*args, "--only", "seed=0", "--smoke"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "2 pending of 2 runs"  # smoke ignores done runs
    assert all("--smoke" in line for line in out[:-1])
    assert cli.main([*args[:6], "--only", "lambda=1"]) == 2
    assert cli.main([*args, "--smoke", "--stage", "2"]) == 2
    assert "stage 1 only" in capsys.readouterr().err


def test_run_skips_running_unless_asked(env, tmp_path, capsys):
    path, _ = env
    cells = load_spec(path).stage1_cells()
    done(tmp_path / "runs", cells[0])
    write_json(
        tmp_path / "runs" / cells[1].experiment / cells[1].run_key / "record.json",
        {"run_key": cells[1].run_key, "job_type": "train", "status": "running"},
    )
    args = ["exp", "run", str(path), "--dry-run", "--wandb", "disabled"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "1 runs are running;" in out
    assert cells[1].run_key not in out and out.splitlines()[-1] == "6 pending of 8 runs"
    assert cli.main([*args, "--include-running"]) == 0
    out = capsys.readouterr().out
    assert cells[1].run_key in out and out.splitlines()[-1] == "7 pending of 8 runs"


def test_select_prints_warnings_and_commit_reminder(env, tmp_path, capsys):
    path, _ = env
    for k, cell in enumerate(load_spec(path).stage1_cells()):
        write_json(
            tmp_path / "runs" / cell.experiment / cell.run_key / "record.json",
            {
                "run_key": cell.run_key,
                "job_type": "train",
                "status": "finished",
                "config": {"git_commit": f"c{k % 2}", "git_dirty": False},
                "summary": {
                    "valid/ndcg@10": 0.1,
                    "best_epoch": 3,
                    "truncated": k == 0,
                    "done": True,
                },
            },
        )
    assert cli.main(["exp", "select", str(path), "--wandb", "disabled"]) == 0
    out = capsys.readouterr().out
    assert "WARNING: mf mixes commits ['c0', 'c1']" in out
    assert "WARNING: mf has 1 truncated runs" in out
    assert (
        out.splitlines()[-1]
        == f"commit {path.parent / 'selection.json'} before stage 2"
    )


def test_run_checks_the_split_once_before_dispatch(env, tmp_path, capsys, monkeypatch):
    path, _ = env
    monkeypatch.setenv("RECSYSUP_DATA", str(tmp_path / "nowhere"))
    monkeypatch.setenv("RECSYSUP_COMMIT", "")  # restored after the test
    monkeypatch.setattr("recsysup.launch.require_clean", lambda: "abc")
    assert cli.main(["exp", "run", str(path), "--wandb", "disabled"]) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "prepare-split toy-l2o-v1" in error


def test_experiment_runs_need_a_clean_tree(env, monkeypatch, capsys):
    path, _ = env

    def dirty():
        raise SpecError("commit your changes first: experiment runs need a clean tree")

    monkeypatch.setattr("recsysup.launch.require_clean", dirty)
    assert cli.main(["exp", "run", str(path), "--wandb", "disabled"]) == 2
    assert "clean tree" in capsys.readouterr().err


def test_smoke_tasks_use_spec_keys(env, monkeypatch):
    path, _ = env
    sent = []
    monkeypatch.setattr(
        "recsysup.launch.dispatch", lambda tasks, *a, **k: sent.extend(tasks)
    )
    monkeypatch.setattr("recsysup.datasets.load_split", lambda name: None)
    assert cli.main(["exp", "run", str(path), "--wandb", "disabled", "--smoke"]) == 0
    spec = load_spec(path)
    keys = {c.run_key for c in spec.stage1_cells()}
    assert sent and all(
        "--smoke" in t and t[t.index("--key") + 1] in keys for t in sent
    )
    assert all(spec.find(t[t.index("--key") + 1]) for t in sent)


def test_run_cell_skips_done_keys(env, tmp_path, capsys):
    path, calls = env
    cell = load_spec(path).stage1_cells()[0]
    done(tmp_path / "runs", cell)
    assert (
        cli.main(["run-cell", str(path), "--key", cell.run_key, "--wandb", "disabled"])
        == 0
    )
    assert calls == [] and "already done" in capsys.readouterr().out
    other = load_spec(path).stage1_cells()[1]
    assert (
        cli.main(["run-cell", str(path), "--key", other.run_key, "--wandb", "offline"])
        == 0
    )
    assert calls[0][0] == other and calls[0][1]["executor"] == "local"
    assert calls[0][1]["wandb_mode"] == "offline"


def test_train_builds_explore_cell(env, capsys):
    _, calls = env
    args = ["train", "--method", "mf", "--dataset", "toy", "--wandb", "disabled"]
    args += ["--profile", "text"]
    args += ["--param", "similarity_weight=0.1", "--param", "learning_rate=1e-3"]
    assert cli.main([*args, "--param", "epochs=5", "--seed", "1"]) == 0
    cell = calls[0][0]
    assert (cell.stage, cell.seed, cell.job_type, cell.experiment) == (
        1,
        1,
        "explore",
        "explore",
    )
    assert cell.params == {
        "epochs": 5,
        "l2": 0.0,
        "learning_rate": 0.001,
        "similarity_weight": 0.1,
    }
    assert cell.profile_spec == {"source": "minilm"}
    assert (
        cli.main([*args[:7], "--profile", "nope", "--param", "similarity_weight=1"])
        == 2
    )
    assert cli.main([*args[:7], "--param", "topk=[5]"]) == 2
    assert cli.main([*args[:7], "--param", "learning_rat=0.1"]) == 2
    assert "did you mean 'learning_rate'" in capsys.readouterr().err


def test_train_on_slurm_renders_remote_task(env, tmp_path, capsys):
    _, calls = env
    args = ["train", "--method", "mf", "--dataset", "toy", "--experiment", "try-lr"]
    args += ["--param", "learning_rate=1e-3", "--executor", "slurm", "--dry-run"]
    args += ["--wandb", "disabled", "--save-topk"]
    assert cli.main(args) == 0
    assert calls == []
    [tasks] = (tmp_path / "runs" / "try-lr" / "slurm").glob("*/tasks.txt")
    task = shlex.split(tasks.read_text())
    assert task[:5] == ["train", "--method", "mf", "--dataset", "toy"]
    assert "--param=learning_rate=1e-3" in task
    assert task[-7:] == [
        "--wandb",
        "disabled",
        "--executor",
        "slurm",
        "--remote",
        "--max-seconds",
        "28200",
    ]
    # The rendered task runs the same command in-process on the node.
    assert cli.main(task) == 0
    assert calls[0][0].job_type == "explore" and calls[0][1]["executor"] == "slurm"
    assert calls[0][1]["max_seconds"] == 28200
    assert calls[0][1]["save_topk"] is True


def test_train_on_queue_submits_a_remote_task(env, tmp_path, monkeypatch):
    _, calls = env
    monkeypatch.setenv("RECSYSUP_SCRATCH", str(tmp_path / "scratch"))
    args = ["train", "--method", "mf", "--dataset", "toy", "--experiment", "try-lr"]
    args += ["--executor", "queue", "--dry-run", "--wandb", "disabled"]
    assert cli.main(args) == 0
    assert calls == []
    [path] = (tmp_path / "runs" / "try-lr" / "queue").glob("*/jobs.json")
    [job] = json.loads(path.read_text())
    task = shlex.split(job["cmd"])
    assert task[:3] == [".venv-lab/bin/python", "-m", "recsysup"]
    assert task[-5:] == ["--wandb", "disabled", "--executor", "queue", "--remote"]
    # The submitted task runs the same command in-process on the lab host.
    assert cli.main(task[3:]) == 0
    assert calls[0][0].job_type == "explore" and calls[0][1]["executor"] == "queue"


def test_export_features_expands_groups(toy_datasets, tmp_path, monkeypatch):
    from recsysup import profiles
    from recsysup.profiles.spec import feature_groups

    calls = []
    monkeypatch.setenv("RECSYSUP_DATA", str(tmp_path))
    monkeypatch.setattr(
        profiles, "export_feature_table", lambda *a: calls.append(a) or "sha"
    )
    args = ["export-features", "toy", "--store", "s.sqlite", "--recipe", "r"]
    args += ["--name", "t2", "--features", "group:review_style4,values_play"]
    assert cli.main(args) == 0
    ids = calls[0][3]
    assert ids == sorted({*feature_groups()["review_style4"], "values_play"})
    assert calls[0][4] == tmp_path / "toy" / "features" / "t2.npz"
    assert cli.main([*args[:-1], "group:nope"]) == 2


def selected(path, root):
    """Done clean stage-1 records and a selection for the spec at ``path``."""
    for cell in load_spec(path).stage1_cells():
        write_json(
            root / cell.experiment / cell.run_key / "record.json",
            {
                "run_key": cell.run_key,
                "job_type": "train",
                "status": "finished",
                "config": {"git_commit": "c0", "git_dirty": False},
                "summary": {"valid/ndcg@10": 0.1, "best_epoch": 3, "done": True},
            },
        )
    assert cli.main(["exp", "select", str(path), "--wandb", "disabled"]) == 0
    return load_spec(path).stage_cells(2)


def test_stage2_refuses_other_code_unless_allowed(env, tmp_path, capsys, monkeypatch):
    path, _ = env
    selected(path, tmp_path / "runs")
    monkeypatch.setenv("RECSYSUP_COMMIT", "")  # restored after the test
    monkeypatch.setattr("recsysup.launch.require_clean", lambda: "abc")
    monkeypatch.setattr(
        "recsysup.launch.stage2_problems", lambda *a: ["abc: code differs"]
    )
    sent = []
    monkeypatch.setattr(
        "recsysup.launch.dispatch", lambda tasks, *a, **k: sent.extend(tasks)
    )
    monkeypatch.setattr("recsysup.datasets.load_split", lambda name: None)
    args = ["exp", "run", str(path), "--stage", "2", "--wandb", "disabled"]
    assert cli.main(args) == 2
    assert "abc: code differs" in capsys.readouterr().err and not sent
    assert cli.main([*args, "--allow-code-change"]) == 0
    assert "WARNING: stage 2 must run" in capsys.readouterr().err and sent
    assert (
        cli.main(["exp", "status", str(path), "--stage", "2", "--wandb", "disabled"])
        == 0
    )
    assert "WARNING: abc: code differs" in capsys.readouterr().out


def test_stage2_run_cell_by_hand_pins_and_checks(env, tmp_path, capsys, monkeypatch):
    path, calls = env
    cell = selected(path, tmp_path / "runs")[0]
    monkeypatch.setenv("RECSYSUP_COMMIT", "")  # restored after the test
    monkeypatch.setattr("recsysup.launch.require_clean", lambda: "abc")
    problems = [["abc: code differs"]]
    monkeypatch.setattr("recsysup.launch.stage2_problems", lambda *a: problems[0])
    args = ["run-cell", str(path), "--key", cell.run_key, "--wandb", "disabled"]
    assert cli.main(args) == 2 and not calls
    problems[0] = []
    assert cli.main(args) == 0 and calls
    import os

    assert os.environ["RECSYSUP_COMMIT"] == "abc"


def test_sample_users_cli(tmp_path, capsys):
    import gzip

    src = tmp_path / "in.json.gz"
    with gzip.open(src, "wt", encoding="utf-8") as f:
        for i in range(5):
            f.write(json.dumps({"reviewerID": f"u{i}", "asin": "a"}) + "\n")
    dst = tmp_path / "out.json.gz"
    assert (
        cli.main(
            ["sample-users", str(src), str(dst), "--fraction", "1.0", "--salt", "s"]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"] == 5 and dst.exists()
    assert (
        cli.main(
            [
                "sample-users",
                str(src),
                str(tmp_path / "x.gz"),
                "--fraction",
                "0",
                "--salt",
                "s",
            ]
        )
        == 2
    )
    assert "fraction" in capsys.readouterr().err
