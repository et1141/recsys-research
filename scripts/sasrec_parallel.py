"""Reviewed, bounded Slurm arrays around the unchanged experiment-007 worker.

This stdlib-only controller never trains in its own allocation. There are no
retries or restarts: retain a failed operation and review it before a new attempt.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

PROTOCOL = "sasrec007-parallel-v1"
QUICK_PROTOCOL = "sasrec007-quick-v1"
OVERNIGHT_PROTOCOL = "sasrec007-overnight-v1"


def protocol(args):
    return (
        OVERNIGHT_PROTOCOL
        if getattr(args, "overnight", False)
        else (QUICK_PROTOCOL if getattr(args, "quick", False) else PROTOCOL)
    )


def overnight_arms():
    return [
        (mode, 0 if mode == "plain" else 0.01, seed, graph)
        for seed in (0, 1, 2)
        for mode, graph in (
            ("plain", "real"),
            ("query", "real"),
            ("query", "shuffled"),
            ("target", "real"),
            ("target", "shuffled"),
        )
    ]


def audit_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "sasrec_audit", Path(__file__).with_name("sasrec_audit.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NATIVE_SHA256 = "1456eb383d36db1953ac12ccc7f0caa914b1b9f8d81830a9de626b82fed2f160"
PILOT_NATIVE_SHA256 = "42d13834042498cbcb0044ec398ca5b441917e07bd30b5c94a2a89f720a15c9a"
ABSOLUTE_STOP = "2026-12-01T03:42:35+00:00"
MODES = ("plain", "residual", "static", "query", "target")
LAMBDAS = (0.001, 0.01, 0.1)
FAILURE_STATES = {
    "BOOT_FAIL",
    "CANCELLED",
    "DEADLINE",
    "FAILED",
    "NODE_FAIL",
    "OUT_OF_MEMORY",
    "PREEMPTED",
    "REVOKED",
    "TIMEOUT",
}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def timestamp():
    return datetime.now(UTC).isoformat()


def remaining(deadline):
    seconds = deadline - time.time()
    if seconds <= 0:
        raise TimeoutError("absolute experiment deadline reached")
    return seconds


def verify_source(root):
    manifest_path = root / "source-manifest.json"
    if digest(manifest_path) != NATIVE_SHA256:
        raise ValueError("unreviewed native source manifest")
    for name, checksum in read(manifest_path)["files"].items():
        path = (root / "source" / name).resolve()
        if (
            not path.is_relative_to((root / "source").resolve())
            or digest(path) != checksum
        ):
            raise ValueError(f"native source changed: {name}")


def verify_reviews(root, review_path, deadline_utc, quick=False, overnight=False):
    verify_source(root)
    previous_path = root / "independent-launch-review.json"
    previous = read(previous_path)
    if (
        previous.get("source_manifest_sha256") != PILOT_NATIVE_SHA256
        or previous.get("verdict")
        != "accepted_for_development_pilot_and_full_subject_to_pilot_health_and_runtime"
        or previous.get("blocking_findings") != []
    ):
        raise ValueError("native independent launch review is not accepted")
    review = read(review_path)
    expected = {
        "accepted": True,
        "approved_protocol": OVERNIGHT_PROTOCOL
        if overnight
        else (QUICK_PROTOCOL if quick else PROTOCOL),
        "native_source_manifest_sha256": NATIVE_SHA256,
        "pilot_native_source_manifest_sha256": PILOT_NATIVE_SHA256,
        "controller_sha256": digest(Path(__file__)),
        "independent_review_sha256": digest(previous_path),
        "max_concurrent_gpus": 4,
        "epochs": 150 if overnight else (20 if quick else 60),
        "deadline_utc": deadline_utc,
    }
    if overnight:
        expected.update(
            fits=15,
            patience=8,
            max_seconds_per_fit=10800,
            controller_max_seconds=43200,
            no_tuning=True,
            arms=[list(arm) for arm in overnight_arms()],
            audit_sha256=digest(Path(__file__).with_name("sasrec_audit.py")),
        )
    if quick:
        expected["fits"] = 3
    if any(review.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "parallel review does not bind this code, protocol, and budget"
        )
    stop = datetime.fromisoformat(deadline_utc)
    if stop.tzinfo is None or (
        not overnight
        and stop.timestamp() > datetime.fromisoformat(ABSOLUTE_STOP).timestamp()
    ):
        raise ValueError("deadline exceeds the authorized absolute stop")
    remaining(stop.timestamp())
    return {"parallel": digest(review_path), "native": digest(previous_path)}


def finite_metrics(metrics, prefix):
    return bool(metrics) and all(
        key.startswith(prefix)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        for key, value in metrics.items()
    )


def validate_fit(root, config, *, pilot=False):
    output = root / "runs" / config["run_id"]
    if read(output / "config.json") != config:
        raise ValueError("fit configuration changed")
    record = read(output / "run.json")
    if any(record.get(key) != value for key, value in config.items()):
        raise ValueError("run record does not match submitted configuration")
    result = record.get("result", {})
    changes = record.get("parameter_max_changes", {})
    if (
        record.get("status") != "finished"
        or record.get("exit_code") != 0
        or record.get("checkpoint_restore_exact") is not True
        or not finite_metrics(result.get("metrics", {}), "valid/")
        or result.get("epochs_completed", 0) <= 0
        or result.get("epochs_completed", 0) > config["epochs"]
        or changes.get("item_embedding.weight", 0) <= 0
        or not any(v > 0 for k, v in changes.items() if k.startswith("trm_encoder."))
        or not all(math.isfinite(v) for v in changes.values())
    ):
        raise ValueError("fit health or validation-only result failed")
    if (
        config["mode"] in ("residual", "static")
        and changes.get("user_embedding.weight", 0) <= 0
    ):
        raise ValueError("residual parameters did not update")
    if pilot and result["epochs_completed"] != 2:
        raise ValueError("pilot did not complete two epochs")
    if (output / "test-topk.jsonl").exists() or (output / "test-metrics.json").exists():
        raise ValueError("TEST output exists before freeze")
    if digest(output / "best.pt") != record.get("checkpoint_sha256"):
        raise ValueError("fit checkpoint changed")
    epochs = [
        json.loads(line) for line in (output / "epochs.jsonl").read_text().splitlines()
    ]
    if len(epochs) != result["epochs_completed"] or not all(
        math.isfinite(row["train/loss"]) and math.isfinite(row["valid/ndcg@10"])
        for row in epochs
    ):
        raise ValueError("invalid epoch history")
    return record


def verify_pilot(root):
    pilot = read(root / "pilot-operation.json")
    if (
        pilot.get("status") != "pilot-finished"
        or pilot.get("exit_code") != 0
        or pilot.get("source_manifest_sha256") != PILOT_NATIVE_SHA256
        or len(pilot.get("runs", [])) != 5
        or {row["mode"] for row in pilot["runs"]} != set(MODES)
    ):
        raise ValueError("a healthy same-source five-mode pilot is required")
    for config in pilot["runs"]:
        if (
            config["source_manifest_sha256"] != PILOT_NATIVE_SHA256
            or config["epochs"] != 2
        ):
            raise ValueError("pilot source or epoch budget differs")
        validate_fit(root, config, pilot=True)
    return digest(root / "pilot-operation.json")


def command(argv, deadline):
    return subprocess.run(
        argv,
        check=True,
        capture_output=True,
        text=True,
        timeout=min(30, remaining(deadline)),
    ).stdout.strip()


def accounting(text, job_id, count):
    """Absent accounting rows are pending evidence, never successful tasks."""
    complete = set()
    for line in text.splitlines():
        fields = line.split("|")
        if len(fields) < 3:
            raise ValueError("malformed sacct output")
        name, state, exit_code = (value.strip() for value in fields[:3])
        state = state.split()[0].rstrip("+")
        if name == job_id and state in FAILURE_STATES:
            raise RuntimeError(f"owned array {job_id}: {state}")
        match = re.fullmatch(re.escape(job_id) + r"_(\d+)", name)
        if match is None:
            continue
        index = int(match[1])
        if index >= count:
            raise ValueError("unexpected array task in accounting")
        if state in FAILURE_STATES or (state == "COMPLETED" and exit_code != "0:0"):
            raise RuntimeError(f"owned task {name}: {state} {exit_code}")
        if state == "COMPLETED":
            complete.add(index)
    return complete == set(range(count))


def select_search(records):
    baseline = {r["mode"]: r for r in records if r["mode"] in ("plain", "residual")}
    choices, selected = {}, [baseline["plain"], baseline["residual"]]
    for mode in ("static", "query", "target"):
        candidates = [r for r in records if r["mode"] == mode]
        best = max(
            candidates,
            key=lambda r: (r["result"]["metrics"]["valid/ndcg@10"], -r["lambda"]),
        )
        zero = baseline["residual" if mode == "static" else "plain"]
        wins = (
            best["result"]["metrics"]["valid/ndcg@10"]
            > zero["result"]["metrics"]["valid/ndcg@10"]
        )
        choices[mode] = {
            "positive_lambda": best["lambda"],
            "positive_run_id": best["run_id"],
            "zero_control_run_id": zero["run_id"],
            "positive_beats_zero": wins,
            "selected_lambda": best["lambda"] if wins else 0,
            "selected_run_id": best["run_id"] if wins else zero["run_id"],
            "positive_role": "selected"
            if wins
            else "positive-regularization-diagnostic",
        }
        selected.append(best)
    return choices, selected


def create_config(root, args, mode, weight, seed, graph="real"):
    audit = read(root / "preparation/audit.json")
    value = {
        "experiment_id": "007-sasrec-profile",
        "run_id": uuid.uuid4().hex,
        "run_class": "development",
        "mode": mode,
        "lambda": weight,
        "seed": seed,
        "graph": graph,
        "pilot": False,
        "epochs": 150
        if getattr(args, "overnight", False)
        else (20 if getattr(args, "quick", False) else 60),
        "patience": 4 if getattr(args, "quick", False) else 8,
        "max_seconds": 10800
        if getattr(args, "overnight", False)
        else (1800 if getattr(args, "quick", False) else 3600),
        "device": "cuda",
        "raw_path": str(args.raw_path.resolve()),
        "artifact_root": str(root),
        "attempt": 1,
        "source_manifest_sha256": NATIVE_SHA256,
        "controller_sha256": digest(Path(__file__)),
        "parallel_protocol": protocol(args),
        "split_manifest_sha256": audit["split_manifest_sha256"],
        "graph_sha256": audit["files"][f"{graph}-graph.npz"],
        "resolved_backbone": {
            "embedding_size": 64,
            "max_length": 50,
            "n_blocks": 2,
            "n_heads": 2,
            "dropout": 0.2,
            "learning_rate": 0.001,
            "batch_size": 256,
            "eval_batch_size": 262144,
            "loss": "BPR",
        },
    }
    value["config_hash"] = canonical_hash(value)
    output = root / "runs" / value["run_id"]
    output.mkdir(parents=True, exist_ok=False)
    save(output / "config.json", value)
    return value


def make_manifest(root, args, phase, configs, deadline, review_hashes, freeze=None):
    rows = []
    for config in configs:
        output = root / "runs" / config["run_id"]
        path = output / ("evaluation-config.json" if phase == "eval" else "config.json")
        if phase == "eval":
            save(path, config)
        rows.append(
            {
                "run_id": config["run_id"],
                "config_path": str(path),
                "config_sha256": digest(path),
            }
        )
    value = {
        "protocol": protocol(args),
        "phase": phase,
        "artifact_root": str(root),
        "python": str(args.python.absolute()),
        "controller_sha256": digest(Path(__file__)),
        "native_source_manifest_sha256": NATIVE_SHA256,
        "review_path": str(args.review.resolve()),
        "review_sha256": review_hashes,
        "deadline_utc": args.deadline_utc,
        "stop_timestamp": deadline,
        "rows": rows,
        "pilot_sha256": digest(root / "pilot-operation.json"),
        "preparation_audit_sha256": digest(root / "preparation/audit.json"),
        "freeze_sha256": digest(freeze) if freeze else None,
        "selection_sha256": digest(root / "parallel-selection.json")
        if freeze
        else None,
    }
    path = root / f"parallel-{phase}-{uuid.uuid4().hex}-tasks.json"
    save(path, value)
    return path


def submit_array(path, deadline):
    manifest = read(path)
    phase = manifest["phase"]
    root = Path(manifest["artifact_root"])
    invocation = [
        manifest["python"],
        str(Path(__file__).resolve()),
        "--task-manifest",
        str(path),
        "--manifest-sha256",
        digest(path),
        "--index",
        '"${SLURM_ARRAY_TASK_ID}"',
    ]
    # Quote all paths while keeping only the explicit array-index expansion live.
    wrapped = shlex.join(invocation[:-1]) + " " + invocation[-1]
    argv = [
        "sbatch",
        "--parsable",
        "--job-name=sasrec007-" + phase,
        "--partition=student-nvidia",
        "--exclude=opus0,opus1",
        "--nodes=1",
        "--gres=gpu:1",
        "--cpus-per-task=4",
        "--mem=20G",
        "--no-requeue",
        "--array=0-" + str(len(manifest["rows"]) - 1) + "%4",
        "--time="
        + (
            "00:10:00"
            if phase == "eval"
            else (
                "03:05:00"
                if manifest["protocol"] == OVERNIGHT_PROTOCOL
                else (
                    "00:35:00" if manifest["protocol"] == QUICK_PROTOCOL else "01:10:00"
                )
            )
        ),
        "--output=" + str(root / "parallel-%A_%a.log"),
        "--wrap",
        wrapped,
    ]
    response = command(argv, deadline)
    job_id = response.split(";")[0]
    if not re.fullmatch(r"\d+", job_id):
        raise ValueError(f"unrecognized sbatch job id: {response!r}")
    return job_id, argv


def task_record_path(manifest, row):
    return (
        Path(manifest["artifact_root"])
        / "runs"
        / row["run_id"]
        / f"task-{manifest['phase']}.json"
    )


def wait_array(job_id, path, deadline, poll_seconds=20):
    manifest = read(path)
    while True:
        remaining(deadline)
        for row in manifest["rows"]:
            record_path = task_record_path(manifest, row)
            try:
                status = read(record_path)
            except FileNotFoundError:
                continue
            if status.get("status") == "failed":
                raise RuntimeError(f"owned worker failed: {row['run_id']}")
        response = command(
            [
                "sacct",
                "--jobs",
                job_id,
                "--array",
                "--noheader",
                "--parsable2",
                "--format=JobID%100,State,ExitCode",
            ],
            deadline,
        )
        if accounting(response, job_id, len(manifest["rows"])):
            records = []
            pending = False
            for row in manifest["rows"]:
                try:
                    status = read(task_record_path(manifest, row))
                except FileNotFoundError:
                    # Accounting and NFS metadata have independent visibility.
                    pending = True
                    continue
                if (
                    status.get("manifest_sha256") != digest(path)
                    or status.get("config_sha256") != row["config_sha256"]
                    or status.get("status") == "failed"
                    or (
                        status.get("status") == "finished"
                        and status.get("exit_code") != 0
                    )
                ):
                    raise ValueError(
                        "terminal array lacks a successful bound worker record"
                    )
                if status.get("status") == "running":
                    pending = True
                    continue
                if status.get("status") != "finished":
                    raise ValueError("invalid worker status")
                try:
                    config = read(row["config_path"])
                    if manifest["phase"] == "fit":
                        records.append(
                            validate_fit(Path(manifest["artifact_root"]), config)
                        )
                    else:
                        metrics = read(
                            Path(row["config_path"]).parent / "test-metrics.json"
                        )
                        if not finite_metrics(metrics, "test/"):
                            raise ValueError("invalid TEST metrics")
                        records.append({**config, "metrics": metrics})
                except FileNotFoundError:
                    pending = True
            if not pending:
                return records
        time.sleep(min(poll_seconds, remaining(deadline)))


def run_phase(
    root, args, phase, configs, state, state_path, deadline, review_hashes, freeze=None
):
    if digest(root / "preparation/audit.json") != state["preparation_audit_sha256"]:
        raise ValueError("preparation audit changed between stages")
    path = make_manifest(root, args, phase, configs, deadline, review_hashes, freeze)
    # Defer interruption until the submitted ID is durably owned, so finally can
    # cancel it even when a signal arrives during sbatch's response.
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    try:
        job_id, argv = submit_array(path, deadline)
        state["owned_arrays"].append(job_id)
        state["phases"].append(
            {
                "manifest": str(path),
                "sha256": digest(path),
                "job_id": job_id,
                "command": argv,
            }
        )
        save(state_path, state)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, blocked)
    result = wait_array(job_id, path, deadline)
    state["completed_arrays"].append(job_id)
    save(state_path, state)
    return result


def controller(args):
    root = args.artifact_root.resolve()
    review_hashes = verify_reviews(
        root,
        args.review,
        args.deadline_utc,
        getattr(args, "quick", False),
        getattr(args, "overnight", False),
    )
    pilot_sha = verify_pilot(root)
    deadline = min(
        datetime.fromisoformat(args.deadline_utc).timestamp(),
        time.time() + (43200 if getattr(args, "overnight", False) else 21600),
    )
    state_path = root / "parallel-operation.json"
    # Exclusive creation prevents accidental duplicate submissions or implicit resume.
    with state_path.open("x") as stream:
        stream.write("{}\n")
    state = {
        "protocol": protocol(args),
        "status": "running",
        "started_at": timestamp(),
        "deadline": deadline,
        "owned_arrays": [],
        "completed_arrays": [],
        "phases": [],
        "controller_sha256": digest(Path(__file__)),
        "review_sha256": review_hashes,
        "native_source_manifest_sha256": NATIVE_SHA256,
        "pilot_sha256": pilot_sha,
        "preparation_audit_sha256": digest(root / "preparation/audit.json"),
        "argv": sys.argv,
        "controller_slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    save(state_path, state)
    try:
        if getattr(args, "overnight", False):
            search = [create_config(root, args, *arm) for arm in overnight_arms()]
            repeats, choices = [], {}
            save(
                root / "parallel-selection.json",
                {
                    "declared_at": timestamp(),
                    "selection_rule": "predeclared-no-search",
                    "choices": {},
                    "arms": [list(arm) for arm in overnight_arms()],
                    "note": "Fifteen fixed fits; no tuning or test-based choice.",
                },
            )
            selected = run_phase(
                root, args, "fit", search, state, state_path, deadline, review_hashes
            )
        elif getattr(args, "quick", False):
            search = [
                create_config(root, args, mode, 0 if mode == "plain" else 0.01, 0)
                for mode in ("plain", "query", "target")
            ]
            selected = run_phase(
                root, args, "fit", search, state, state_path, deadline, review_hashes
            )
            repeats, choices = [], {}
            save(
                root / "parallel-selection.json",
                {
                    "declared_at": timestamp(),
                    "selection_rule": "predeclared-no-search",
                    "choices": {},
                    "arms": [
                        {"mode": c["mode"], "lambda": c["lambda"], "seed": 0}
                        for c in search
                    ],
                    "note": "Three fixed arms; no lambda selection or test-based choice.",
                },
            )
        else:
            search = [
                create_config(root, args, mode, 0, 0) for mode in ("plain", "residual")
            ]
            search += [
                create_config(root, args, mode, weight, 0)
                for mode in ("static", "query", "target")
                for weight in LAMBDAS
            ]
            records = run_phase(
                root, args, "fit", search, state, state_path, deadline, review_hashes
            )
            choices, selected = select_search(records)
            save(
                root / "parallel-selection.json",
                {
                    "selected_at": timestamp(),
                    "choices": choices,
                    "metric": "valid/ndcg@10",
                    "zero_wins_ties": True,
                },
            )
            repeats = [
                create_config(
                    root,
                    args,
                    mode,
                    0
                    if mode in ("plain", "residual")
                    else choices[mode]["positive_lambda"],
                    seed,
                )
                for seed in (1, 2)
                for mode in MODES
            ]
            repeats += [
                create_config(
                    root, args, mode, choices[mode]["positive_lambda"], seed, "shuffled"
                )
                for mode in ("static", "query", "target")
                for seed in (0, 1, 2)
            ]
            selected += run_phase(
                root, args, "fit", repeats, state, state_path, deadline, review_hashes
            )
        # Recheck every fit record before freezing any checkpoint or TEST call.
        for config in search + repeats:
            validate_fit(root, config)
        frozen = []
        evaluation = []
        for record in selected:
            original = root / "runs" / record["run_id"] / "config.json"
            config = read(original)
            config["frozen_checkpoint_sha256"] = record["checkpoint_sha256"]
            evaluation.append(config)
            frozen.append(
                {
                    "run_id": record["run_id"],
                    "checkpoint_sha256": record["checkpoint_sha256"],
                    "config_sha256": digest(original),
                    "mode": record["mode"],
                    "lambda": record["lambda"],
                    "seed": record["seed"],
                    "graph": record["graph"],
                    "role": choices[record["mode"]]["positive_role"]
                    if record["mode"] in choices
                    else (
                        "predeclared-comparison"
                        if getattr(args, "quick", False)
                        or getattr(args, "overnight", False)
                        else "selected-control"
                    ),
                }
            )
        freeze = root / "parallel-frozen-selection.json"
        save(
            freeze,
            {
                "frozen_at": timestamp(),
                "selection_sha256": digest(root / "parallel-selection.json"),
                "native_source_manifest_sha256": NATIVE_SHA256,
                "runs": frozen,
            },
        )
        results = run_phase(
            root,
            args,
            "eval",
            evaluation,
            state,
            state_path,
            deadline,
            review_hashes,
            freeze,
        )
        save(root / "parallel-results.json", results)
        state.update(status="finished", exit_code=0)
        if getattr(args, "overnight", False) and not audit_module().write_audit(
            root, root / "audit.md", state
        ):
            raise ValueError(
                "independent export audit failed; see artifact-root audit.md"
            )
    except BaseException as error:
        state.update(
            status="failed", exit_code=1, error=f"{type(error).__name__}: {error}"
        )
        if getattr(args, "overnight", False):
            audit_module().write_audit(root, root / "audit.md", state)
        raise
    finally:
        state["cancellation"] = []
        for job_id in state["owned_arrays"]:
            if job_id not in state["completed_arrays"]:
                try:
                    result = subprocess.run(
                        ["scancel", job_id],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    state["cancellation"].append(
                        {
                            "job_id": job_id,
                            "exit_code": result.returncode,
                            "stderr": result.stderr,
                        }
                    )
                except (OSError, subprocess.SubprocessError) as error:
                    state["cancellation"].append(
                        {"job_id": job_id, "error": str(error)}
                    )
        state["ended_at"] = timestamp()
        save(state_path, state)


def run_child(argv, env, cwd, timeout, log):
    """Kill the entire native process group on timeout, interrupt, or failure."""
    child = subprocess.Popen(
        argv,
        env=env,
        cwd=cwd,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        return child.wait(timeout=timeout)
    except BaseException:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        raise


def environment(deadline):
    try:
        gpu = command(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version",
                "--format=csv,noheader",
            ],
            deadline,
        )
    except (OSError, subprocess.SubprocessError) as error:
        gpu = f"unavailable: {type(error).__name__}: {error}"
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "gpu": gpu,
        "packages": {
            d.metadata["Name"]: d.version for d in importlib.metadata.distributions()
        },
        "environment": {
            key: os.environ.get(key)
            for key in (
                "SLURM_JOB_ID",
                "SLURM_ARRAY_JOB_ID",
                "SLURM_ARRAY_TASK_ID",
                "SLURM_JOB_NODELIST",
                "CUDA_VISIBLE_DEVICES",
            )
        },
    }


def task(args):
    path = args.task_manifest.resolve()
    if digest(path) != args.manifest_sha256:
        raise ValueError("task manifest changed")
    manifest = read(path)
    if manifest["protocol"] not in (
        PROTOCOL,
        QUICK_PROTOCOL,
        OVERNIGHT_PROTOCOL,
    ) or manifest["controller_sha256"] != digest(Path(__file__)):
        raise ValueError("unreviewed task controller")
    if args.index is None or not 0 <= args.index < len(manifest["rows"]):
        raise ValueError("array index out of bounds")
    root = Path(manifest["artifact_root"]).resolve()
    row = manifest["rows"][args.index]
    output = root / "runs" / row["run_id"]
    if not re.fullmatch(
        r"[a-f0-9]{32}", row["run_id"]
    ) or not output.resolve().is_relative_to(root / "runs"):
        raise ValueError("invalid task output path")
    record_path = task_record_path(manifest, row)
    if record_path.exists():
        raise FileExistsError("task already attempted; retries are disabled")
    record = {
        "status": "running",
        "started_at": timestamp(),
        "phase": manifest["phase"],
        "manifest_sha256": args.manifest_sha256,
        "config_sha256": row["config_sha256"],
        "controller_sha256": digest(Path(__file__)),
        "native_source_manifest_sha256": NATIVE_SHA256,
    }
    save(record_path, record)
    try:
        deadline = manifest["stop_timestamp"]
        if deadline > datetime.fromisoformat(manifest["deadline_utc"]).timestamp():
            raise ValueError("task deadline exceeds reviewed stop")
        remaining(deadline)
        if digest(root / "pilot-operation.json") != manifest["pilot_sha256"]:
            raise ValueError("pilot changed after submission")
        quick = manifest["protocol"] == QUICK_PROTOCOL
        overnight = manifest["protocol"] == OVERNIGHT_PROTOCOL
        reviews = verify_reviews(
            root,
            Path(manifest["review_path"]),
            manifest["deadline_utc"],
            quick,
            overnight,
        )
        if reviews != manifest["review_sha256"]:
            raise ValueError("review changed after submission")
        config_path = Path(row["config_path"])
        expected_name = (
            "evaluation-config.json" if manifest["phase"] == "eval" else "config.json"
        )
        if (
            config_path.resolve() != (output / expected_name).resolve()
            or digest(config_path) != row["config_sha256"]
        ):
            raise ValueError("task configuration changed")
        config = read(config_path)
        original = {
            key: value
            for key, value in config.items()
            if key not in ("config_hash", "frozen_checkpoint_sha256")
        }
        if (
            canonical_hash(original) != config["config_hash"]
            or config["run_id"] != row["run_id"]
            or config["artifact_root"] != str(root)
            or config["source_manifest_sha256"] != NATIVE_SHA256
            or config["epochs"] != (150 if overnight else (20 if quick else 60))
            or config["patience"] != (4 if quick else 8)
            or config["max_seconds"]
            != (10800 if overnight else (1800 if quick else 3600))
            or config["parallel_protocol"] != manifest["protocol"]
        ):
            raise ValueError("task configuration identity or budget differs")
        if quick and (
            config["mode"] not in ("plain", "query", "target")
            or config["seed"] != 0
            or config["graph"] != "real"
            or config["lambda"] != (0 if config["mode"] == "plain" else 0.01)
        ):
            raise ValueError("quick task differs from the predeclared comparison")
        if (
            overnight
            and (config["mode"], config["lambda"], config["seed"], config["graph"])
            not in overnight_arms()
        ):
            raise ValueError("overnight task differs from the predeclared comparison")
        audit_path = root / "preparation/audit.json"
        if digest(audit_path) != manifest["preparation_audit_sha256"]:
            raise ValueError("preparation audit changed after submission")
        audit = read(audit_path)
        graph_path = root / "preparation" / f"{config['graph']}-graph.npz"
        if (
            audit["split_manifest_sha256"] != config["split_manifest_sha256"]
            or digest(graph_path) != config["graph_sha256"]
        ):
            raise ValueError("prepared graph or split differs from fit configuration")
        if manifest["phase"] == "eval":
            freeze = root / "parallel-frozen-selection.json"
            selection = root / "parallel-selection.json"
            if (
                digest(freeze) != manifest["freeze_sha256"]
                or digest(selection) != manifest["selection_sha256"]
            ):
                raise ValueError("selection or freeze changed")
            frozen = read(freeze)
            if len(frozen["runs"]) != (
                15 if overnight else (3 if quick else 24)
            ) or frozen["selection_sha256"] != digest(selection):
                raise ValueError("incomplete checkpoint freeze")
            if overnight and (
                len({row["run_id"] for row in frozen["runs"]}) != 15
                or {
                    (row["mode"], row["lambda"], row["seed"], row["graph"])
                    for row in frozen["runs"]
                }
                != set(overnight_arms())
            ):
                raise ValueError("incomplete predeclared overnight checkpoint freeze")
            found = False
            for frozen_row in frozen["runs"]:
                directory = root / "runs" / frozen_row["run_id"]
                if (
                    digest(directory / "best.pt") != frozen_row["checkpoint_sha256"]
                    or digest(directory / "config.json") != frozen_row["config_sha256"]
                ):
                    raise ValueError("frozen checkpoint or fit configuration changed")
                if frozen_row["run_id"] == config["run_id"]:
                    found = (
                        frozen_row["checkpoint_sha256"]
                        == config["frozen_checkpoint_sha256"]
                    )
            if not found:
                raise ValueError("evaluation task is absent from checkpoint freeze")
        elif manifest["phase"] != "fit" or manifest["freeze_sha256"] is not None:
            raise ValueError("invalid task phase")
        env = os.environ.copy()
        env.update(
            PYTHONPATH=f"{root / 'source/src'}:{root / 'encoder-deps'}",
            PYTHONDONTWRITEBYTECODE="1",
            WANDB_MODE="disabled",
            OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="4",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            TOKENIZERS_PARALLELISM="false",
        )
        argv = [
            manifest["python"],
            "-u",
            "-m",
            "recsysup.training.sasrec_experiment",
            "--evaluate-config" if manifest["phase"] == "eval" else "--worker-config",
            str(config_path),
        ]
        record.update(command=argv, runtime_environment=environment(deadline))
        save(record_path, record)
        timeout = min(
            600 if manifest["phase"] == "eval" else config["max_seconds"] + 180,
            remaining(deadline) - 10,
        )
        if timeout <= 0:
            raise TimeoutError("insufficient time for bounded process termination")
        with (output / f"native-{manifest['phase']}.log").open("w") as log:
            exit_code = run_child(argv, env, root / "source", timeout, log)
        record.update(
            exit_code=exit_code, status="finished" if exit_code == 0 else "failed"
        )
        if exit_code != 0:
            raise RuntimeError(f"native worker exited {exit_code}")
    except BaseException as error:
        record.update(
            status="failed",
            exit_code=record.get("exit_code", 1),
            error=f"{type(error).__name__}: {error}",
        )
        raise
    finally:
        record["ended_at"] = timestamp()
        save(record_path, record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--raw-path", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--deadline-utc")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true")
    modes.add_argument("--overnight", action="store_true")
    parser.add_argument("--concurrency", type=int, choices=(4,), default=4)
    parser.add_argument("--task-manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--index", type=int)
    args = parser.parse_args(argv)

    def interrupted(signum, frame):
        raise InterruptedError(f"received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    if args.task_manifest:
        if not args.manifest_sha256:
            parser.error("--manifest-sha256 is required for a task")
        task(args)
    else:
        if not all((args.artifact_root, args.raw_path, args.review)):
            parser.error("--artifact-root, --raw-path and --review are required")
        if not (args.quick or args.overnight):
            parser.error("--quick or --overnight is required")
        if args.overnight and not args.deadline_utc:
            parser.error("--overnight requires an explicit reviewed --deadline-utc")
        args.deadline_utc = args.deadline_utc or ABSOLUTE_STOP
        controller(args)


if __name__ == "__main__":
    main()
