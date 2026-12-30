"""Selection, status and dispatch of pending cells to an executor.

Executors run one ``recsysup`` command per task (``run-cell <spec> --key <key>``
or ``train ... --remote``): ``local`` (one subprocess per task), ``slurm`` (one
rendered array job over a tasks file), ``queue`` (one job per task in the lab
queue ``q``) or ``modal`` (one queued call per task of a deployed
``recsysup.modal_app``). Remote executors
refuse a dirty Git tree, so every remote run is traceable to a commit. Slurm
and queue jobs pin HEAD in ``RECSYSUP_COMMIT``; ``run_cell`` refuses another or
a dirty checkout. Slurm tasks get ``--max-seconds`` = ``--time`` - 10 minutes,
(Modal: 2 minutes), so a timeout ends as a failed run, not as one left running.
"""

import math
import os
import re
import shlex
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from recsysup.core import SELECTION_METRIC, stable_hash
from recsysup.run import ROOT, write_json
from recsysup.spec import Cell, Spec, SpecError

METRIC = f"valid/{SELECTION_METRIC}"
SLURM_TIME = "08:00:00"
SLURM_MARGIN = 600  # seconds between the training deadline and Slurm's kill
MODAL_MARGIN = 120  # the same for Modal, which bills the margin
SCRATCH = {
    "WANDB_DIR": "wandb",
    "WANDB_CACHE_DIR": "wandb-cache",
    "WANDB_DATA_DIR": "wandb-data",
    "HF_HOME": "huggingface",
    "TORCH_HOME": "torch",
    "XDG_CACHE_HOME": "cache",
}
PASSED = ("RECSYSUP_DATA", "RECSYSUP_RUNS", "WANDB_PROJECT", "WANDB_ENTITY")
QUEUE = "/Ziob/333490/queue"  # the q project on cymes; override: RECSYSUP_QUEUE
LAB_PYTHON = ".venv-lab/bin/python"  # q convention: the lab venv in the checkout


def select(spec: Spec, records: dict[str, dict]) -> dict:
    """Best cell per variant by mean VALID metric over stage-1 seeds; write it.

    Every stage-1 run must be done and come from a clean Git tree. Per variant
    the selection records the commits used and the truncated runs (training
    ended by the epoch budget), which ``exp select`` reports as warnings.
    """
    cells = spec.stage1_cells()
    if missing := [
        c.run_key
        for c in cells
        if c.run_key not in records or records[c.run_key]["status"] != "done"
    ]:
        raise SpecError(f"{len(missing)} stage-1 runs are not done: {missing[:5]}")
    if dirty := [
        c.run_key
        for c in cells
        if records[c.run_key]["config"].get("git_dirty") is not False
    ]:
        raise SpecError(
            f"{len(dirty)} stage-1 runs used a dirty or unknown Git tree: {dirty[:5]}"
        )
    by_variant: dict[str, dict[str, list[Cell]]] = {}
    for cell in cells:
        by_variant.setdefault(cell.variant, {}).setdefault(cell.cell_id, []).append(
            cell
        )
    variants, candidates = {}, {}
    for variant, by_cell in by_variant.items():
        means = {}
        for cell_id, runs in by_cell.items():
            summaries = [records[c.run_key]["summary"] for c in runs]
            if any(key.startswith("test/") for s in summaries for key in s):
                raise SpecError("a stage-1 record contains TEST metrics")
            means[cell_id] = statistics.fmean(s[METRIC] for s in summaries)
        best = max(means, key=means.__getitem__)  # ties: first cell in spec order
        runs = by_cell[best]
        best_epochs = [records[c.run_key]["summary"]["best_epoch"] for c in runs]
        every = [records[c.run_key] for runs in by_cell.values() for c in runs]
        candidates[variant] = means
        variants[variant] = {
            "cell_id": best,
            "mean": means[best],
            "n": len(runs),
            "n_cells": len(by_cell),
            "best_epochs": best_epochs,
            "epochs": math.ceil(statistics.median(best_epochs)),
            "run_keys": [c.run_key for c in runs],
            "git_commits": sorted({r["config"]["git_commit"] for r in every}),
            "truncated_runs": sum(r["summary"].get("truncated") is True for r in every),
        }
    selection = {
        "experiment": spec.experiment,
        "metric": METRIC,
        "rule": "max mean over stage-1 seeds per variant; ties keep spec order",
        "epochs_rule": "ceil(median(best_epoch of the selected cell's runs))",
        "variants": variants,
        "candidates": candidates,
        "stage1_run_keys": sorted(c.run_key for c in cells),
    }
    selection["sha256"] = stable_hash(selection)
    write_json(spec.selection_path, selection)
    return selection


def status(cells: list[Cell], records: dict[str, dict]) -> list[tuple]:
    return [
        (c, records[c.run_key]["status"] if c.run_key in records else "missing")
        for c in cells
    ]


# Code that can change results. Launch-only modules are left out, so a fix to
# dispatch or tracking does not block stage 2.
CODE_PATHS = (
    "src",
    "configs",
    "pyproject.toml",
    "uv.lock",
    *(
        f":(exclude)src/recsysup/{name}.py"
        for name in ("__main__", "cli", "launch", "modal_app")
    ),
)


def stage2_problems(
    selection: dict, records: dict[str, dict], cells: list[Cell], head: str | None
) -> list[str]:
    """Reasons why stage-2 results may not come from the stage-1 code.

    Checks done stage-2 records (clean tree, code equal to every stage-1 commit)
    and, with ``head``, the commit that would run the pending cells.
    """
    base = sorted({c for v in selection["variants"].values() for c in v["git_commits"]})

    def changed(commit: str) -> list[str]:
        files = set()
        for stage1 in base:
            diff = subprocess.run(
                ["git", "diff", "--name-only", stage1, commit, "--", *CODE_PATHS],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            if diff.returncode:
                return [f"<cannot compare with {stage1[:9]}: fetch both commits>"]
            files |= set(diff.stdout.split())
        return sorted(files)

    problems = []
    commits: dict[str, list[str]] = {}
    for cell in cells:
        record = records.get(cell.run_key)
        if not record or record["status"] != "done":
            continue
        config = record.get("config", {})
        if config.get("git_dirty") is not False:
            problems.append(f"{cell.run_key}: dirty or unknown Git tree")
        elif commit := config.get("git_commit"):
            commits.setdefault(commit, []).append(cell.run_key)
        else:
            problems.append(f"{cell.run_key}: no Git commit recorded")
    if head is not None:
        commits.setdefault(head, []).append("pending runs")
    for commit, keys in commits.items():
        if files := changed(commit):
            problems.append(
                f"{commit[:9]} ({', '.join(keys[:3])}): code differs from stage 1 "
                f"in {', '.join(files[:5])}"
            )
    return problems


def require_clean() -> str:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--untracked-files=normal"):
        raise SpecError("commit your changes first: experiment runs need a clean tree")
    return git("rev-parse", "HEAD")


def launch(
    spec: Spec,
    cells: list[Cell],
    executor: str,
    *,
    wandb_mode: str,
    done: set[str],
    smoke: bool = False,
    dry_run: bool = False,
    runs_root: Path,
    slurm: dict | None = None,
    gpu: str = "T4",
) -> list[str]:
    """Dispatch cells that are not done (smoke: all cells); return their keys."""
    keys = [c.run_key for c in cells if smoke or c.run_key not in done]
    path = spec.path
    if executor == "modal":  # the remote checkout lives at another path
        if not path.is_relative_to(ROOT):
            raise SpecError("modal runs need a spec inside the repository")
        path = path.relative_to(ROOT)
    common = ["run-cell", str(path), "--wandb", wandb_mode, "--executor", executor]
    tasks = [[*common, *(["--smoke"] if smoke else []), "--key", k] for k in keys]
    dispatch(
        tasks,
        executor,
        label=spec.experiment,
        wandb_mode=wandb_mode,
        dry_run=dry_run,
        runs_root=runs_root,
        slurm=slurm,
        gpu=gpu,
    )
    return keys


def dispatch(
    tasks: list[list[str]],
    executor: str,
    *,
    label: str,
    wandb_mode: str,
    dry_run: bool,
    runs_root: Path,
    slurm: dict | None = None,
    gpu: str = "T4",
) -> None:
    """Run each task (``recsysup`` arguments) on the executor.

    ``slurm`` holds the Slurm options; Modal uses its ``parallel`` and ``time``."""
    if not tasks:
        return
    if executor == "local":
        failed = 0
        for task in tasks:
            command = [sys.executable, "-m", "recsysup", *task]
            print(shlex.join(command), flush=True)
            if not dry_run:
                failed += subprocess.run(command, check=False).returncode != 0
        if failed:
            print(f"{failed} of {len(tasks)} runs failed", file=sys.stderr)
    elif executor == "slurm":
        slurm = {"time": SLURM_TIME, **(slurm or {})}
        budget = slurm_seconds(slurm["time"]) - SLURM_MARGIN
        if budget <= 0:
            raise SpecError("Slurm --time must exceed 10 minutes")
        tasks = with_deadline(tasks, budget)
        commit = None if dry_run else require_clean()
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        directory = runs_root / label / "slurm" / stamp
        directory.mkdir(parents=True, exist_ok=True)
        lines = "".join(shlex.join(task) + "\n" for task in tasks)
        (directory / "tasks.txt").write_text(lines, encoding="utf-8")
        script = directory / "job.sbatch"
        text = render_sbatch(label, directory, len(tasks), commit=commit, **slurm)
        script.write_text(text, encoding="utf-8")
        print(script)
        if not dry_run:
            subprocess.run(["sbatch", str(script)], check=True)
    elif executor == "queue":
        commit = None if dry_run else require_clean()
        jobs = queue_jobs(tasks, label, commit=commit)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        path = runs_root / label / "queue" / stamp / "jobs.json"
        write_json(path, jobs)
        submit = [f"{os.environ.get('RECSYSUP_QUEUE', QUEUE)}/.venv-cymes/bin/q"]
        submit += ["submit", str(path)]
        print("\n".join(job["cmd"] for job in jobs))
        print(shlex.join(submit))
        if not dry_run:
            for directory in {job["env"][name] for job in jobs for name in SCRATCH}:
                Path(directory).mkdir(parents=True, exist_ok=True)
            subprocess.run(submit, check=True)
    elif executor == "modal":
        if wandb_mode != "online":
            raise SpecError("modal runs need --wandb online (records live in W&B)")
        limits = {"parallel": 1, "time": "01:00:00", **(slurm or {})}
        seconds = slurm_seconds(limits["time"])
        if seconds <= MODAL_MARGIN:
            raise SpecError("Modal --time must exceed 2 minutes")
        tasks = with_deadline(tasks, seconds - MODAL_MARGIN)
        print("\n".join(shlex.join(task) for task in tasks))
        print(
            f"{len(tasks)} runs on up to {limits['parallel']} {gpu}: "
            f"at most {len(tasks) * seconds / 3600:.1f} GPU-hours without preemptions"
        )
        if not dry_run:
            dispatch_modal(
                tasks,
                require_clean(),
                label=label,
                gpu=gpu,
                containers=limits["parallel"],
                seconds=seconds,
            )
    else:
        raise SpecError(f"unknown executor {executor!r}")


def with_deadline(tasks: list[list[str]], seconds: int) -> list[list[str]]:
    """Tasks that stop training after ``seconds``; an explicit limit wins."""
    return [
        task if "--max-seconds" in task else [*task, "--max-seconds", str(seconds)]
        for task in tasks
    ]


def queue_jobs(
    tasks: list[list[str]],
    label: str,
    *,
    commit: str | None,
    environ: dict | None = None,
) -> list[dict]:
    """Jobs in the q ``jobs.json`` format; q runs each ``cmd`` in ``workdir``
    (this checkout) on a lab host and rewrites ``/Ziob`` to ``/ziob``.

    ``commit`` (None only for dry runs) becomes ``RECSYSUP_COMMIT``.
    """
    environ = os.environ if environ is None else environ
    scratch = environ.get("RECSYSUP_SCRATCH")
    if not scratch:
        raise SpecError("set RECSYSUP_SCRATCH to a scratch directory (not /home)")
    env = {name: environ[name] for name in PASSED if environ.get(name)}
    env |= {name: f"{scratch}/{sub}" for name, sub in SCRATCH.items()}
    env |= {"RECSYSUP_COMMIT": commit} if commit else {}
    return [
        {
            "name": f"{label}/{task[task.index('--key') + 1]}"
            if "--key" in task
            else label,
            "cmd": shlex.join([LAB_PYTHON, "-m", "recsysup", *task]),
            "workdir": str(ROOT),
            "env": env,
        }
        for task in tasks
    ]


def dispatch_modal(
    tasks: list[list[str]],
    commit: str,
    *,
    label: str,
    gpu: str,
    containers: int,
    seconds: int,
) -> None:
    """Deploy an app with a bundle of HEAD and queue one call per task.

    A deployed app does not need this process: queued calls continue when the
    laptop sleeps. Every launch gets its own app, so a later launch cannot change
    the code of queued calls.
    """
    bundle = ROOT / ".tools/modal-source/source.bundle"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "bundle", "create", str(bundle), "HEAD"], cwd=ROOT, check=True
    )
    # modal_app reads these when it is imported.
    os.environ["RECSYSUP_MODAL_GPU"] = gpu
    os.environ["RECSYSUP_MODAL_CONTAINERS"] = str(containers)
    os.environ["RECSYSUP_MODAL_TIMEOUT"] = str(seconds)
    import modal

    from recsysup import modal_app

    name = f"recsysup-{label[:30]}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"
    with modal.enable_output():
        modal_app.app.deploy(name=name)
    # The W&B project must match the one local status and select read, even
    # if the Modal secret sets another. RECSYSUP_COMMIT as Slurm and queue.
    env = {
        "WANDB_PROJECT": os.environ.get("WANDB_PROJECT", "recsysup"),
        "RECSYSUP_COMMIT": commit,
    }
    if entity := os.environ.get("WANDB_ENTITY"):
        env["WANDB_ENTITY"] = entity
    run_remote = modal.Function.from_name(name, "run_remote")
    for task in tasks:
        run_remote.spawn(commit, task, env)
    print(f"{len(tasks)} calls queued. Logs: modal app logs {name}")
    print(f"Stop the app when all runs are done: modal app stop {name}")


def slurm_seconds(time: str) -> int:
    """Seconds of a Slurm time limit in ``[D-]HH:MM:SS`` form."""
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d\d):(\d\d)", time)
    if not match:
        raise SpecError(f"Slurm --time must be [D-]HH:MM:SS, got {time!r}")
    days, hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def render_sbatch(
    label: str,
    directory: Path,
    count: int,
    *,
    parallel: int = 2,
    partition: str = "student-nvidia",
    time: str = SLURM_TIME,
    commit: str | None = None,
    python: str = sys.executable,
    environ: dict | None = None,
) -> str:
    """One array job; task i runs line i+1 of tasks.txt (``recsysup`` arguments).

    ``commit`` (None only for dry runs) becomes ``RECSYSUP_COMMIT``.
    """
    environ = os.environ if environ is None else environ
    pinned = (
        f"export RECSYSUP_COMMIT={commit}\n"
        if commit
        else "# dry run: no commit pinned\n"
    )
    scratch = (
        f"export RECSYSUP_SCRATCH={shlex.quote(environ['RECSYSUP_SCRATCH'])}\n"
        if environ.get("RECSYSUP_SCRATCH")
        else ""
    )
    pythonpath = (
        f"export PYTHONPATH={shlex.quote(environ['PYTHONPATH'])}\n"
        if environ.get("PYTHONPATH")
        else ""
    )
    passed = "".join(
        f"export {name}={shlex.quote(environ[name])}\n"
        for name in PASSED
        if environ.get(name)
    )
    caches = "".join(
        f'export {name}="$RECSYSUP_SCRATCH/{sub}"\n' for name, sub in SCRATCH.items()
    )
    tasks = shlex.quote(str(directory / "tasks.txt"))
    return f"""#!/bin/bash
#SBATCH --job-name={label[:12]}
#SBATCH --partition={partition}
#SBATCH --exclude=opus1
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --array=0-{count - 1}%{parallel}
#SBATCH --time={time}
#SBATCH --output={directory}/slurm-%A_%a.out
set -euo pipefail
unset WANDB_SERVICE
{scratch}: "${{RECSYSUP_SCRATCH:?set RECSYSUP_SCRATCH to a scratch directory (not /home)}}"
{pinned}{pythonpath}{passed}{caches}mkdir -p {" ".join(f'"${name}"' for name in SCRATCH)}
cd {shlex.quote(str(ROOT))}
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {tasks})
eval "exec {shlex.quote(python)} -m recsysup $ARGS"
"""
