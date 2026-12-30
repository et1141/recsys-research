import contextlib
import json
import os
import shlex
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

import recsysup
from recsysup import launch, run
from recsysup import spec as spec_module
from recsysup.run import write_json
from recsysup.spec import SpecError, load_spec

SPEC = """
dataset = "toy-l2o-v1"
seeds = 2
confirm_seeds = 3
[[arm]]
method = "mf"
params = { learning_rate = [0.001, 0.01], similarity_weight = [0, 0.1] }
profile = ["text"]
"""


@pytest.fixture
def spec(tmp_path, monkeypatch, toy_datasets):
    registry = tmp_path / "profiles.toml"
    registry.write_text('[text]\nsource = "minilm"\n', encoding="utf-8")
    monkeypatch.setattr(spec_module, "PROFILES", registry)
    monkeypatch.setattr(spec_module, "parse_profile", lambda name, raw: dict(raw))
    path = tmp_path / "exp" / "013-demo" / "spec.toml"
    path.parent.mkdir(parents=True)
    path.write_text(SPEC, encoding="utf-8")
    return load_spec(path)


class Guarded(dict):
    """A stage-1 summary that fails if anything reads a TEST metric."""

    def __getitem__(self, key):
        assert not key.startswith("test/"), key
        return super().__getitem__(key)

    def get(self, key, default=None):
        assert not key.startswith("test/"), key
        return super().get(key, default)


def stage1_records(spec, score, best_epoch=lambda cell: 3, commit=lambda cell: "c"):
    return {
        c.run_key: {
            "status": "done",
            "config": {"git_commit": commit(c), "git_dirty": False},
            "summary": Guarded(
                {
                    "valid/ndcg@10": score(c),
                    "best_epoch": best_epoch(c),
                    "truncated": best_epoch(c) == 9,
                    "done": True,
                }
            ),
        }
        for c in spec.stage1_cells()
    }


def test_select_best_mean_valid_and_median_epochs(spec):
    def score(cell):  # lr 0.01 wins on mean, although lr 0.001 has the single best seed
        lr = cell.params["learning_rate"]
        return {(0.001, 0): 0.30, (0.001, 1): 0.0, (0.01, 0): 0.2, (0.01, 1): 0.2}[
            (lr, cell.seed)
        ]

    epochs = {0: 3, 1: 4}
    selection = launch.select(
        spec, stage1_records(spec, score, lambda c: epochs[c.seed])
    )
    assert set(selection["variants"]) == {"mf", "mf+text"}
    for variant in selection["variants"].values():
        chosen = next(c for c in spec.cells if c.cell_id == variant["cell_id"])
        assert chosen.params["learning_rate"] == 0.01
        assert variant["mean"] == pytest.approx(0.2)
        assert variant["best_epochs"] == [3, 4] and variant["epochs"] == 4  # ceil(3.5)
    saved = json.loads(spec.selection_path.read_text())
    assert saved == json.loads(json.dumps(selection))
    assert saved["stage1_run_keys"] == sorted(c.run_key for c in spec.stage1_cells())
    stage2 = spec.stage_cells(2)
    assert len(stage2) == 2 * 3
    assert {c.selection for c in stage2} == {saved["sha256"]}
    assert {c.seed for c in stage2} == set(spec.confirm_seeds)


def test_select_records_commits_cells_and_truncated_runs(spec):
    records = stage1_records(
        spec,
        lambda c: 0.1,
        best_epoch=lambda c: 9 if c.seed == 0 else 3,
        commit=lambda c: "b" if c.variant == "mf+text" and c.seed == 1 else "a",
    )
    variants = launch.select(spec, records)["variants"]
    assert variants["mf"]["git_commits"] == ["a"]
    assert variants["mf+text"]["git_commits"] == ["a", "b"]
    assert variants["mf"]["n_cells"] == variants["mf+text"]["n_cells"] == 2
    assert variants["mf"]["truncated_runs"] == 2  # seed 0 of both cells


@pytest.mark.parametrize("dirty", [True, None])
def test_select_refuses_runs_from_a_dirty_tree(spec, dirty):
    records = stage1_records(spec, lambda c: 0.1)
    first = spec.stage1_cells()[0].run_key
    records[first]["config"]["git_dirty"] = dirty
    with pytest.raises(SpecError, match="dirty"):
        launch.select(spec, records)
    assert not spec.selection_path.exists()


def test_select_refuses_incomplete_or_test_metrics(spec):
    records = stage1_records(spec, lambda c: 0.1)
    first = spec.stage1_cells()[0].run_key
    with pytest.raises(SpecError, match="not done"):
        launch.select(spec, {**records, first: {"status": "failed"}})
    records[first]["summary"] = Guarded({"valid/ndcg@10": 0.1, "test/ndcg@10": 0.9})
    with pytest.raises(SpecError, match="TEST"):
        launch.select(spec, records)
    assert not spec.selection_path.exists()


def test_stage2_without_selection_fails(spec):
    with pytest.raises(SpecError, match="exp select"):
        spec.stage_cells(2)


def write_record(root, cell, status, done):
    write_json(
        root / cell.experiment / cell.run_key / "record.json",
        {
            "run_key": cell.run_key,
            "job_type": cell.job_type,
            "status": status,
            "config": {},
            "summary": {"done": done},
        },
    )


def test_status_and_idempotent_local_launch(spec, tmp_path, monkeypatch, capsys):
    cells = spec.stage1_cells()
    root = tmp_path / "runs"
    write_record(root, cells[0], "finished", True)
    write_record(root, cells[1], "failed", False)
    write_record(root, replace(cells[2], job_type="explore"), "finished", True)
    write_record(root, replace(cells[3], job_type="smoke"), "finished", True)
    records = run.local_records(spec.experiment, root)
    states = [state for _, state in launch.status(cells, records)]
    assert states == ["done", "failed"] + ["missing"] * (len(cells) - 2)

    calls = []
    monkeypatch.setattr(
        launch.subprocess,
        "run",
        lambda command, check: (
            calls.append(command) or type("R", (), {"returncode": 0})
        ),
    )
    keys = launch.launch(
        spec,
        cells,
        "local",
        wandb_mode="disabled",
        done=run.done_keys(records),
        runs_root=root,
    )
    assert keys == [c.run_key for c in cells[1:]]
    assert [c[c.index("--key") + 1] for c in calls] == keys
    assert calls[0][2:5] == ["recsysup", "run-cell", str(spec.path)]
    calls.clear()
    keys = launch.launch(
        spec,
        cells,
        "local",
        wandb_mode="disabled",
        done=run.done_keys(records),
        runs_root=root,
        smoke=True,
        dry_run=True,
    )
    assert len(keys) == len(cells) and calls == []  # smoke ignores done; dry run
    assert "--smoke" in capsys.readouterr().out


def test_slurm_render_and_dry_run(spec, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("dry run must not call git or sbatch")

    monkeypatch.setattr(launch.subprocess, "run", forbidden)
    monkeypatch.setattr(launch.subprocess, "check_output", forbidden)
    monkeypatch.setenv("RECSYSUP_RUNS", "/Ziob/runs")
    monkeypatch.delenv("RECSYSUP_DATA", raising=False)
    cells = spec.stage1_cells()
    root = tmp_path / "runs"
    keys = launch.launch(
        spec,
        cells,
        "slurm",
        wandb_mode="online",
        done=set(),
        runs_root=root,
        dry_run=True,
    )
    [directory] = (root / spec.experiment / "slurm").iterdir()
    tasks = [
        shlex.split(line) for line in (directory / "tasks.txt").read_text().splitlines()
    ]
    assert [task[task.index("--key") + 1] for task in tasks] == keys
    # 8 h Slurm limit minus 10 minutes: a timeout ends as a failed run.
    assert all(task[-2:] == ["--max-seconds", "28200"] for task in tasks)
    assert tasks[0][:6] == [
        "run-cell",
        str(spec.path),
        "--wandb",
        "online",
        "--executor",
        "slurm",
    ]
    script = (directory / "job.sbatch").read_text()
    assert f"#SBATCH --array=0-{len(keys) - 1}%2" in script
    assert "#SBATCH --partition=student-nvidia" in script
    assert "#SBATCH --gres=gpu:1" in script
    for name in launch.SCRATCH:
        assert f'export {name}="$RECSYSUP_SCRATCH/' in script
    assert "export RECSYSUP_RUNS=/Ziob/runs" in script
    assert "RECSYSUP_DATA" not in script
    assert 'sed -n "$((SLURM_ARRAY_TASK_ID + 1))p"' in script
    assert 'eval "exec ' in script and "-m recsysup $ARGS" in script
    assert "RECSYSUP_COMMIT" not in script.replace("# dry run: no commit pinned", "")


def test_slurm_job_pins_the_clean_head(spec, tmp_path, monkeypatch):
    submitted = []
    monkeypatch.setattr(launch, "require_clean", lambda: "abc123")
    monkeypatch.setattr(
        launch.subprocess, "run", lambda command, check: submitted.append(command)
    )
    launch.launch(
        spec,
        spec.stage1_cells(),
        "slurm",
        wandb_mode="online",
        done=set(),
        runs_root=tmp_path,
        slurm={"time": "1-00:30:00"},
    )
    [script] = (tmp_path / spec.experiment / "slurm").glob("*/job.sbatch")
    assert submitted == [["sbatch", str(script)]]
    text = script.read_text()
    assert "export RECSYSUP_COMMIT=abc123\n" in text
    assert "#SBATCH --time=1-00:30:00" in text
    tasks = (script.parent / "tasks.txt").read_text()
    assert tasks.count(f"--max-seconds {24 * 3600 + 30 * 60 - 600}") == 8


# Fields accepted by q's ``Job.from_dict`` (/Ziob/333490/queue/src/q/job.py).
QUEUE_FIELDS = {"cmd", "workdir", "name", "env"}
QUEUE_ALLOWED = QUEUE_FIELDS | {
    "ping_interval_sec",
    "gpu_busy_cooldown_sec",
    "priority",
}


def test_queue_dry_run_writes_jobs_only(spec, tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("dry run must not call git or q")

    monkeypatch.setattr(launch.subprocess, "run", forbidden)
    monkeypatch.setattr(launch.subprocess, "check_output", forbidden)
    monkeypatch.setenv("RECSYSUP_SCRATCH", "/Ziob/scratch")
    monkeypatch.setenv("RECSYSUP_RUNS", "/Ziob/runs")
    monkeypatch.delenv("RECSYSUP_DATA", raising=False)
    monkeypatch.delenv("RECSYSUP_QUEUE", raising=False)
    root = tmp_path / "runs"
    keys = launch.launch(
        spec,
        spec.stage1_cells(),
        "queue",
        wandb_mode="online",
        done=set(),
        runs_root=root,
        dry_run=True,
    )
    [path] = (root / spec.experiment / "queue").glob("*/jobs.json")
    jobs = json.loads(path.read_text())
    assert all(set(job) == QUEUE_FIELDS <= QUEUE_ALLOWED for job in jobs)
    tasks = [shlex.split(job["cmd"]) for job in jobs]
    assert [task[task.index("--key") + 1] for task in tasks] == keys
    assert tasks[0][:9] == [
        ".venv-lab/bin/python",
        "-m",
        "recsysup",
        "run-cell",
        str(spec.path),
        "--wandb",
        "online",
        "--executor",
        "queue",
    ]
    assert "--max-seconds" not in tasks[0]  # q has no time limit to undercut
    assert {job["workdir"] for job in jobs} == {str(launch.ROOT)}
    assert jobs[0]["name"] == f"{spec.experiment}/{keys[0]}"
    env = jobs[0]["env"]
    assert env["RECSYSUP_RUNS"] == "/Ziob/runs"
    assert "RECSYSUP_DATA" not in env and "RECSYSUP_COMMIT" not in env
    assert {env[name] for name in launch.SCRATCH} == {
        f"/Ziob/scratch/{sub}" for sub in launch.SCRATCH.values()
    }
    out = capsys.readouterr().out
    assert f"/Ziob/333490/queue/.venv-cymes/bin/q submit {path}" in out


def test_queue_submits_jobs_pinned_to_the_clean_head(spec, tmp_path, monkeypatch):
    submitted = []
    monkeypatch.setattr(launch, "require_clean", lambda: "abc123")
    monkeypatch.setattr(
        launch.subprocess, "run", lambda command, check: submitted.append(command)
    )
    monkeypatch.setenv("RECSYSUP_SCRATCH", str(tmp_path / "scratch"))
    monkeypatch.setenv("RECSYSUP_QUEUE", "/opt/q")
    launch.launch(
        spec,
        spec.stage1_cells(),
        "queue",
        wandb_mode="online",
        done=set(),
        runs_root=tmp_path,
    )
    [path] = (tmp_path / spec.experiment / "queue").glob("*/jobs.json")
    assert submitted == [["/opt/q/.venv-cymes/bin/q", "submit", str(path)]]
    jobs = json.loads(path.read_text())
    assert len(jobs) == 8
    assert {job["env"]["RECSYSUP_COMMIT"] for job in jobs} == {"abc123"}
    assert all((tmp_path / "scratch" / sub).is_dir() for sub in launch.SCRATCH.values())


def test_queue_needs_a_scratch_directory(spec, tmp_path, monkeypatch):
    monkeypatch.delenv("RECSYSUP_SCRATCH", raising=False)
    with pytest.raises(SpecError, match="RECSYSUP_SCRATCH"):
        launch.dispatch(
            [["run-cell", "--key", "k"]],
            "queue",
            label="x",
            wandb_mode="online",
            dry_run=True,
            runs_root=tmp_path,
        )


@pytest.mark.parametrize("time", ["00:10:00", "8h", "1:00"])
def test_slurm_time_must_leave_a_training_budget(spec, tmp_path, time):
    with pytest.raises(SpecError, match="time"):
        launch.dispatch(
            [["run-cell"]],
            "slurm",
            label="x",
            wandb_mode="online",
            dry_run=True,
            runs_root=tmp_path,
            slurm={"time": time},
        )


def test_remote_executors_refuse_dirty_tree(spec, tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    monkeypatch.setattr(launch.subprocess, "check_output", lambda *a, **k: " M x.py")
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **k: 1 / 0)
    with pytest.raises(SpecError, match="clean tree"):
        launch.launch(
            spec,
            spec.stage1_cells(),
            "slurm",
            wandb_mode="online",
            done=set(),
            runs_root=tmp_path,
        )
    with pytest.raises(SpecError, match="clean tree"):
        launch.launch(
            spec,
            spec.stage1_cells(),
            "queue",
            wandb_mode="online",
            done=set(),
            runs_root=tmp_path,
        )
    with pytest.raises(SpecError, match="clean tree"):
        launch.launch(
            spec,
            spec.stage1_cells(),
            "modal",
            wandb_mode="online",
            done=set(),
            runs_root=tmp_path,
        )


def test_modal_needs_online_wandb(spec, tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    with pytest.raises(SpecError, match="online"):
        launch.launch(
            spec,
            spec.stage1_cells(),
            "modal",
            wandb_mode="offline",
            done=set(),
            runs_root=tmp_path,
            dry_run=True,
        )


def test_stage2_problems_compare_code_with_stage1(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path,
            text=True,
        ).strip()

    def commit(path, text):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8")
        git("add", path)
        git("commit", "-q", "-m", path)
        return git("rev-parse", "HEAD")

    git("init", "-q")
    stage1 = commit("src/model.py", "a")
    notes = commit("research/report.md", "notes")  # no code change
    launcher = commit("src/recsysup/launch.py", "dispatch fix")  # not result code
    changed = commit("src/model.py", "b")
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    selection = {"variants": {"mf": {"git_commits": [stage1]}}}
    cells = [SimpleNamespace(run_key=k) for k in ("ok", "dirty", "late", "todo")]

    def done(commit, dirty=False):
        config = {"git_commit": commit, "git_dirty": dirty}
        return {"status": "done", "config": config}

    records = {
        "ok": done(notes),
        "dirty": done(notes, dirty=True),
        "late": done(changed),
        "todo": {"status": "running", "config": {}},
    }
    problems = launch.stage2_problems(selection, records, cells, None)
    assert problems == [
        "dirty: dirty or unknown Git tree",
        f"{changed[:9]} (late): code differs from stage 1 in src/model.py",
    ]
    assert launch.stage2_problems(selection, {}, cells, notes) == []
    assert launch.stage2_problems(selection, {}, cells, launcher) == []
    unknown = {"variants": {"mf": {"git_commits": ["f" * 40]}}}
    assert launch.stage2_problems(unknown, {}, cells, notes) == [
        f"{notes[:9]} (pending runs): code differs from stage 1 in "
        + "<cannot compare with fffffffff: fetch both commits>"
    ]
    assert launch.stage2_problems(selection, {}, cells, changed) == [
        f"{changed[:9]} (pending runs): code differs from stage 1 in src/model.py"
    ]


def test_modal_queues_one_call_per_run_in_a_new_app(spec, tmp_path, monkeypatch):
    calls, deployed, looked_up = [], [], []
    remote = SimpleNamespace(spawn=lambda *args: calls.append(args))

    def deploy(name):
        settings = {
            key.removeprefix("RECSYSUP_MODAL_"): value
            for key, value in os.environ.items()
            if key.startswith("RECSYSUP_MODAL_")
        }
        deployed.append((name, settings))

    modal = SimpleNamespace(
        enable_output=contextlib.nullcontext,
        Function=SimpleNamespace(
            from_name=lambda *names: looked_up.append(names) or remote
        ),
    )
    app = SimpleNamespace(app=SimpleNamespace(deploy=deploy))
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setitem(sys.modules, "recsysup.modal_app", app)
    monkeypatch.setattr(recsysup, "modal_app", app, raising=False)
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    monkeypatch.setattr(launch, "require_clean", lambda: "c" * 40)
    monkeypatch.setattr(launch.subprocess, "run", lambda *args, **kwargs: None)
    for name in ("GPU", "CONTAINERS", "TIMEOUT"):  # restored afterwards
        monkeypatch.setenv(f"RECSYSUP_MODAL_{name}", "old")
    monkeypatch.setenv("WANDB_PROJECT", "project")
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    tasks = [["run-cell", "spec.toml", "--key", key] for key in ("a", "b", "c")]

    launch.dispatch(
        tasks,
        "modal",
        label="038-movies",
        wandb_mode="online",
        dry_run=False,
        runs_root=tmp_path,
        slurm={"parallel": 8, "partition": "p", "time": "00:20:00"},
        gpu="A10",
    )

    [(name, settings)] = deployed
    assert name.startswith("recsysup-038-movies-")
    assert settings == {
        "GPU": "A10",
        "CONTAINERS": "8",
        "TIMEOUT": "1200",
    }
    assert looked_up == [(name, "run_remote")]
    env = {"WANDB_PROJECT": "project", "RECSYSUP_COMMIT": "c" * 40}
    limit = ["--max-seconds", "1080"]  # two minutes before Modal stops the call
    assert calls == [("c" * 40, [*task, *limit], env) for task in tasks]
