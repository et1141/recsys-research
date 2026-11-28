"""Bounded detached batch: shuffle 11, shuffle 42, and validation-only tuning."""

import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import modal

ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "recsysup-detached-batch"
EXPERIMENT = "002-pemf-cd-text-similarity"
SOURCE_RUN = "a209efd3"
PROFILE_SHA = "6e71f06b6968132edde57b16cd3e7899c0006f61e112da7f4718ea27c6b17562"
app = modal.App(APP_NAME)
volume = modal.Volume.from_name("recsysup-ranking")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_sync(
        uv_project_dir=str(ROOT),
        frozen=True,
        extra_options="--no-dev",
        uv_version="0.13.7",
    )
    .add_local_dir(
        ROOT / ".tools/modal-source",
        "/source-input",
        ignore=lambda p: p.name != "source.bundle",
    )
)
RESOURCES = {
    "image": image,
    "gpu": "L40S",
    "cpu": (8, 8),
    "memory": (16384, 16384),
    "retries": 0,
    "scaledown_window": 2,
    "volumes": {"/persist": volume},
    "secrets": [
        modal.Secret.from_name("recsysup-wandb", required_keys=["WANDB_API_KEY"])
    ],
}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_directory(root, run_id):
    """Return the run directory, including a repeated ID from a volume download."""
    base = root / "research/experiments" / EXPERIMENT / "artifacts"
    directory = base / run_id
    if not (directory / "ranking.json").is_file():
        nested = directory / run_id
        if (nested / "ranking.json").is_file() and nested.resolve().is_relative_to(
            base.resolve()
        ):
            directory = nested
    if not (directory / "ranking.json").is_file():
        raise FileNotFoundError(f"missing ranking.json for {run_id}")
    return directory


def check_workspace_source(root):
    """Ignore only the three volume links, then enforce clean source provenance."""
    # Directory-only .gitignore patterns do not cover symlink entries.
    with (root / ".git/info/exclude").open("a", encoding="utf-8") as stream:
        stream.write(
            "\n/data\n"
            "/research/experiments/001-pemf-cd-reproduction/artifacts\n"
            "/research/experiments/002-pemf-cd-text-similarity/artifacts\n"
        )
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=root,
        text=True,
    ).strip():
        raise ValueError("workspace source is dirty after linking operational volumes")


@contextmanager
def workspace(commit, batch_id, job):
    volume.reload()
    directory = Path("/persist/artifacts") / EXPERIMENT / batch_id / job
    directory.mkdir(parents=True, exist_ok=True)
    # Commit a claim BEFORE training. Infrastructure replay fails closed.
    claim = directory / "claim.json"
    with claim.open("x", encoding="utf-8") as stream:
        json.dump(
            {"commit": commit, "started_at": datetime.now(UTC).isoformat()}, stream
        )
    volume.commit()
    state = {"status": "running", "commit": commit, "batch_id": batch_id, "job": job}
    write_json(directory / "job.json", state)
    try:
        with tempfile.TemporaryDirectory(prefix="recsysup-batch-") as temporary:
            root = Path(temporary) / "source"
            subprocess.run(
                ["git", "clone", "--quiet", "/source-input/source.bundle", str(root)],
                check=True,
            )
            actual = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
            if actual != commit:
                raise ValueError("bundle commit mismatch")
            (root / "data").symlink_to("/persist/data", target_is_directory=True)
            for experiment in ("001-pemf-cd-reproduction", EXPERIMENT):
                target = Path("/persist/artifacts") / experiment
                target.mkdir(parents=True, exist_ok=True)
                (root / "research/experiments" / experiment / "artifacts").symlink_to(
                    target, target_is_directory=True
                )
            check_workspace_source(root)
            yield root, directory, state
            state["status"] = "finished"
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        state["ended_at"] = datetime.now(UTC).isoformat()
        write_json(directory / "job.json", state)
        volume.commit()


def train(root, directory, run_id, variant, extra):
    env = {
        **os.environ,
        "PYTHONPATH": str(root / "src"),
        "HF_HOME": "/persist/huggingface",
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
    }
    command = [
        sys.executable,
        "-m",
        "recsysup.training.ranking_run",
        "--variant",
        variant,
        "--run-id",
        run_id,
        "--max-seconds",
        "900",
        "--device",
        "cuda",
        "--wandb",
        "online",
        "--profile-source-run",
        SOURCE_RUN,
        "--profile-source-sha256",
        PROFILE_SHA,
        *extra,
    ]
    with (directory / f"{run_id}.log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen(
            command,
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = child.wait(timeout=925)
        except BaseException:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise
    if code:
        raise RuntimeError(f"run {run_id} exited {code}; inspect retained logs")
    output = root / "research/experiments" / EXPERIMENT / "artifacts" / run_id
    record = json.loads((output / "run.json").read_text())
    if record["status"] != "finished" or record["exit_code"] != 0:
        raise RuntimeError("training did not finalize successfully")
    volume.commit()
    return output, json.loads((output / "ranking.json").read_text())


def tuning_candidate(root, run_id, coefficient, commit):
    """Fail closed before scores can enter the validation comparison."""
    from recsysup.training.ranking import BPRSettings
    from recsysup.training.ranking_run import TUNING_PROTOCOL

    if run_id == SOURCE_RUN or re.fullmatch(r"[0-9a-f]{8}", run_id) is None:
        raise ValueError("tuning requires a fresh run ID")
    directory = run_directory(root, run_id)
    config = json.loads((directory / "config.json").read_text())
    record = json.loads((directory / "run.json").read_text())
    result = json.loads((directory / "ranking.json").read_text())
    required = {
        "protocol_id": TUNING_PROTOCOL,
        "protocol_version": "4-recbole-tuning-draft",
        "training_engine": "recbole",
        "evaluation_protocol": "recbole-full-sort-v1",
        "validation_only": True,
        "pilot": False,
        "variant": "mf-text",
        "experiment_id": EXPERIMENT,
        "profile_source_run": SOURCE_RUN,
        "profile_source_sha256": PROFILE_SHA,
        "similarity_weight": coefficient,
    }
    if any(config.get(key) != value for key, value in required.items()):
        raise ValueError("incompatible tuning protocol/configuration")
    for key in (
        *BPRSettings.__dataclass_fields__,
        "seed",
        "split_identity",
        "dataset_id",
        "dataset_version",
        "profile_source_config_hash",
        "profile_recipe_sha256",
        "config_hash",
    ):
        if key not in config or config[key] is None:
            raise ValueError(f"missing tuning configuration: {key}")
    if (
        record.get("run_id") != run_id
        or record.get("status") != "finished"
        or record.get("exit_code") != 0
        or record.get("git", {}).get("commit") != commit
        or record.get("git", {}).get("dirty") is not False
        or not record.get("manifest_sha256")
    ):
        raise ValueError("invalid tuning run provenance")
    for key in (
        "protocol_id",
        "training_engine",
        "evaluation_protocol",
        "validation_only",
        "variant",
        "similarity_weight",
        "config_hash",
    ):
        if record.get(key) != config[key]:
            raise ValueError("tuning record/configuration mismatch")
    metrics = result["metrics"]
    score = metrics["valid/ndcg@10"]
    if (
        any(key.startswith("test/") for key in metrics)
        or isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        or not 0 <= score <= 1
    ):
        raise ValueError("invalid validation-only tuning metrics")
    # Only the treatment and bookkeeping may differ across candidates.
    identity = {
        key: value
        for key, value in config.items()
        if key not in {"similarity_weight", "attempt", "config_hash"}
    }
    identity.update(code_commit=commit, manifest_sha256=record["manifest_sha256"])
    return {
        "run_id": run_id,
        "similarity_weight": coefficient,
        "validation_ndcg10": score,
        "identity": identity,
    }


def choose(candidates):
    """Stable ties prefer the freshly trained 0.01 candidate, listed first."""
    if (
        len(candidates) != 3
        or len({candidate["run_id"] for candidate in candidates}) != 3
        or {candidate["similarity_weight"] for candidate in candidates}
        != {0.01, 0.003, 0.03}
    ):
        raise ValueError("exactly three distinct fresh tuning candidates required")
    for candidate in candidates:
        score = candidate["validation_ndcg10"]
        if (
            candidate["run_id"] == SOURCE_RUN
            or not candidate.get("identity")
            or candidate["identity"] != candidates[0]["identity"]
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("incompatible or malformed tuning candidate")
    return max(candidates, key=lambda candidate: candidate["validation_ndcg10"])


def selected_test(root, winner):
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    if (
        tuning_candidate(root, winner["run_id"], winner["similarity_weight"], commit)
        != winner
    ):
        raise ValueError("selected winner changed after validation selection")
    import torch
    import wandb

    from recsysup.training.ranking import (
        BPRSettings,
        evaluate,
        load_benchmark,
        load_checkpoint,
    )

    directory = run_directory(root, winner["run_id"])
    config = json.loads((directory / "config.json").read_text())
    settings = BPRSettings(
        **{key: config[key] for key in BPRSettings.__dataclass_fields__}
    )
    data = root / "data/processed/amazon-instruments-v1-draft"
    benchmark = load_benchmark(data, data.name, settings)
    from recsysup.models.profile import ProfileBPR

    model = ProfileBPR(benchmark.config, benchmark.train_loader.dataset).to(
        settings.device
    )
    load_checkpoint(directory / "best.pt", model, benchmark)
    with torch.no_grad():
        metrics = evaluate(
            model,
            benchmark,
            split="test",
            settings=settings,
            output_path=directory / "test-topk.jsonl",
        )
    write_json(
        directory / "selected-test.json",
        {"selection": "validation_only", "metrics": metrics},
    )
    record = json.loads((directory / "run.json").read_text())
    pieces = urlparse(record["wandb"]["url"]).path.strip("/").split("/")
    run = wandb.Api(timeout=30).run("/".join([*pieces[-4:-2], winner["run_id"]]))
    for key, value in metrics.items():
        run.summary[key] = value
    run.summary["selection_phase"] = "validation-selected-test"
    run.summary.update()
    return metrics


@app.function(**RESOURCES, timeout=1200, max_containers=2)
def shuffle_job(commit: str, batch_id: str, permutation_seed: int, run_id: str):
    if permutation_seed not in (11, 42):
        raise ValueError("only the two authorized permutation seeds are allowed")
    with workspace(commit, batch_id, f"shuffle-{permutation_seed}") as (
        root,
        directory,
        state,
    ):
        _, result = train(
            root,
            directory,
            run_id,
            "mf-text-shuffled",
            ["--shuffle-seed", str(permutation_seed)],
        )
        state.update(run_id=run_id, result=result, review_status="pending")
    return state


@app.function(**RESOURCES, timeout=3600, max_containers=1)
def tuning_job(commit: str, batch_id: str, trial_ids: list[str]):
    if (
        len(trial_ids) != 3
        or len(set(trial_ids)) != 3
        or any(
            not isinstance(run_id, str)
            or re.fullmatch(r"[0-9a-f]{8}", run_id) is None
            or run_id == SOURCE_RUN
            for run_id in trial_ids
        )
    ):
        raise ValueError("exactly three distinct fresh trial IDs required")
    with workspace(commit, batch_id, "similarity-tuning") as (root, directory, state):
        candidates = []
        for coefficient, run_id in zip((0.01, 0.003, 0.03), trial_ids, strict=True):
            train(
                root,
                directory,
                run_id,
                "mf-text",
                ["--similarity-weight", str(coefficient), "--validation-only"],
            )
            candidates.append(tuning_candidate(root, run_id, coefficient, commit))
            write_json(directory / "candidates.json", candidates)
        winner = choose(candidates)
        state.update(candidates=candidates, winner=winner, review_status="pending")
        # Freeze the decision durably before reading/evaluating the selected test.
        write_json(directory / "selection.json", state)
        volume.commit()
        state["selected_test_metrics"] = selected_test(root, winner)
    return state


def submit(manifest_path):
    path = Path(manifest_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    if subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True
    ).strip():
        raise ValueError("submit from the clean isolated source worktree")
    plan = {
        "batch_id": "batch-" + secrets.token_hex(4),
        "commit": commit,
        "status": "submitting",
        "created_at": datetime.now(UTC).isoformat(),
        "calls": [],
        "run_ids": [secrets.token_hex(4) for _ in range(5)],
    }
    if len(set(plan["run_ids"])) != 5 or SOURCE_RUN in plan["run_ids"]:
        raise ValueError("submission requires five distinct fresh run IDs")
    # Never silently re-submit a partially accepted batch.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    try:
        shuffle = modal.Function.from_name(APP_NAME, "shuffle_job")
        tuning = modal.Function.from_name(APP_NAME, "tuning_job")
        for seed, run_id in zip((11, 42), plan["run_ids"][:2], strict=True):
            call = shuffle.spawn(commit, plan["batch_id"], seed, run_id)
            plan["calls"].append(
                {"job": f"shuffle-{seed}", "call_id": call.object_id, "run_id": run_id}
            )
            write_json(path, plan)
        call = tuning.spawn(commit, plan["batch_id"], plan["run_ids"][2:])
        plan["calls"].append(
            {
                "job": "similarity-tuning",
                "call_id": call.object_id,
                "run_ids": plan["run_ids"][2:],
            }
        )
        plan["status"] = "submitted"
        write_json(path, plan)
    except BaseException:
        plan["status"] = "partial-or-unknown; inspect calls, do not automatically retry"
        write_json(path, plan)
        raise
    print(json.dumps(plan, indent=2), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--submit", required=True, help="new local submission-manifest path"
    )
    submit(parser.parse_args().submit)
