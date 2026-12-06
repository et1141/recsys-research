"""Selection, status and dispatch of pending cells to an executor.

Executors run one ``recsysup`` command per task (``run-cell <spec> --key <key>``
or ``train ... --remote``): ``local`` (one subprocess per task), ``slurm`` (one
rendered array job over a tasks file) or ``modal`` (``.map`` in
``recsysup.modal_app``). Slurm and Modal
refuse a dirty Git tree, so every remote run is traceable to a commit.
"""

import math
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
SCRATCH = {
    "WANDB_DIR": "wandb",
    "WANDB_CACHE_DIR": "wandb-cache",
    "WANDB_DATA_DIR": "wandb-data",
    "HF_HOME": "huggingface",
    "TORCH_HOME": "torch",
    "XDG_CACHE_HOME": "cache",
}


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


def require_clean() -> str:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--untracked-files=normal"):
        raise SpecError("commit your changes first: remote runs need a clean tree")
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
) -> None:
    """Run each task (``recsysup`` arguments) on the executor."""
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
        if not dry_run:
            require_clean()
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        directory = runs_root / label / "slurm" / stamp
        directory.mkdir(parents=True, exist_ok=True)
        lines = "".join(shlex.join(task) + "\n" for task in tasks)
        (directory / "tasks.txt").write_text(lines, encoding="utf-8")
        script = directory / "job.sbatch"
        text = render_sbatch(label, directory, len(tasks), **(slurm or {}))
        script.write_text(text, encoding="utf-8")
        print(script)
        if not dry_run:
            subprocess.run(["sbatch", str(script)], check=True)
    elif executor == "modal":
        if wandb_mode != "online":
            raise SpecError("modal runs need --wandb online (records live in W&B)")
        print("\n".join(shlex.join(task) for task in tasks))
        if not dry_run:
            dispatch_modal(tasks, require_clean())
    else:
        raise SpecError(f"unknown executor {executor!r}")


def dispatch_modal(tasks: list[list[str]], commit: str) -> None:
    """Bundle HEAD for the image, then map the tasks over Modal containers."""
    bundle = ROOT / ".tools/modal-source/source.bundle"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "bundle", "create", str(bundle), "HEAD"], cwd=ROOT, check=True
    )
    import modal

    from recsysup import modal_app

    with modal.enable_output(), modal_app.app.run():
        results = list(
            modal_app.run_remote.map(
                [commit] * len(tasks), tasks, return_exceptions=True
            )
        )
    if failed := [t for t, r in zip(tasks, results, strict=True) if r != 0]:
        print(f"{len(failed)} of {len(tasks)} Modal runs failed", file=sys.stderr)


def render_sbatch(
    label: str,
    directory: Path,
    count: int,
    *,
    parallel: int = 2,
    partition: str = "student-nvidia",
    time: str = "08:00:00",
    python: str = sys.executable,
    environ: dict | None = None,
) -> str:
    """One array job; task i runs line i+1 of tasks.txt (``recsysup`` arguments)."""
    import os

    environ = os.environ if environ is None else environ
    passed = "".join(
        f"export {name}={shlex.quote(environ[name])}\n"
        for name in ("RECSYSUP_DATA", "RECSYSUP_RUNS", "WANDB_PROJECT", "WANDB_ENTITY")
        if environ.get(name)
    )
    caches = "".join(
        f'export {name}="$RECSYSUP_SCRATCH/{sub}"\n' for name, sub in SCRATCH.items()
    )
    tasks = shlex.quote(str(directory / "tasks.txt"))
    return f"""#!/bin/bash
#SBATCH --job-name={label[:12]}
#SBATCH --partition={partition}
#SBATCH --gres=gpu:1
#SBATCH --array=0-{count - 1}%{parallel}
#SBATCH --time={time}
#SBATCH --output={directory}/slurm-%A_%a.out
set -euo pipefail
: "${{RECSYSUP_SCRATCH:?set RECSYSUP_SCRATCH to a scratch directory (not /home)}}"
{passed}{caches}mkdir -p {" ".join(f'"${name}"' for name in SCRATCH)}
cd {shlex.quote(str(ROOT))}
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {tasks})
eval "exec {shlex.quote(python)} -m recsysup $ARGS"
"""
