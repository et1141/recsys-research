"""Recover summaries from a completed, failed-controller SASRec development run.

This command never submits, cancels, trains, evaluates, or rewrites retained
experiment evidence. An independent recovery review binds the new code and the
original failed operation before three new recovery outputs can be created.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

PROTOCOL = "sasrec007-readonly-finalize-v1"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def snapshot(root, original, frozen):
    paths = [
        root / name
        for name in (
            "parallel-operation.json",
            "audit.md",
            "parallel-frozen-selection.json",
            "parallel-selection.json",
            "pilot-operation.json",
            "source-manifest.json",
            "independent-launch-review.json",
            "preparation/audit.json",
        )
    ]
    for phase in original["phases"]:
        paths.append(Path(phase["manifest"]))
        paths.append(Path(read(phase["manifest"])["review_path"]))
    for fit in frozen["runs"]:
        directory = root / "runs" / fit["run_id"]
        if not directory.resolve().is_relative_to((root / "runs").resolve()):
            raise ValueError("frozen run escapes artifact root")
        paths.extend(
            directory / name
            for name in (
                "config.json",
                "evaluation-config.json",
                "run.json",
                "best.pt",
                "best.identity.json",
                "epochs.jsonl",
                "task-fit.json",
                "task-eval.json",
                "test-metrics.json",
                "test-topk.jsonl",
            )
        )
    return {str(path): digest(path) for path in sorted(set(paths))}


def validate_health(root, original, frozen, native):
    native.verify_source(root)
    if digest(root / "pilot-operation.json") != original["pilot_sha256"]:
        raise ValueError("pilot operation changed")
    native.verify_pilot(root)
    previous = root / "independent-launch-review.json"
    if digest(previous) != original["review_sha256"]["native"]:
        raise ValueError("original native review changed")
    if read(previous).get("blocking_findings") != []:
        raise ValueError("original native review has blockers")
    start = datetime.fromisoformat(original["started_at"]).timestamp()
    freeze_time = datetime.fromisoformat(frozen["frozen_at"]).timestamp()
    fit_ends, eval_starts = [], []
    for fit in frozen["runs"]:
        directory = root / "runs" / fit["run_id"]
        config, record = read(directory / "config.json"), read(directory / "run.json")
        result, changes = record["result"], record["parameter_max_changes"]
        if (
            not native.finite_metrics(result["metrics"], "valid/")
            or not 1 <= result["epochs_completed"] <= config["epochs"]
            or changes.get("item_embedding.weight", 0) <= 0
            or not any(
                v > 0 for k, v in changes.items() if k.startswith("trm_encoder.")
            )
            or not all(math.isfinite(v) for v in changes.values())
        ):
            raise ValueError("fit parameter updates or validation health failed")
        epochs = [
            json.loads(line)
            for line in (directory / "epochs.jsonl").read_text().splitlines()
        ]
        if len(epochs) != result["epochs_completed"] or not all(
            math.isfinite(row["train/loss"]) and math.isfinite(row["valid/ndcg@10"])
            for row in epochs
        ):
            raise ValueError("fit epoch history failed")
        for phase in ("fit", "eval"):
            task = read(directory / f"task-{phase}.json")
            began, ended = (
                datetime.fromisoformat(task[key]).timestamp()
                for key in ("started_at", "ended_at")
            )
            if (
                not start <= began <= ended <= original["deadline"]
                or task["controller_sha256"] != original["controller_sha256"]
                or task["native_source_manifest_sha256"]
                != original["native_source_manifest_sha256"]
            ):
                raise ValueError("task source identity or completion budget differs")
            (fit_ends if phase == "fit" else eval_starts).append(
                ended if phase == "fit" else began
            )
    if max(fit_ends) > freeze_time or freeze_time > min(eval_starts):
        raise ValueError("all fits must finish before freeze and first TEST")


def finalize(root, review_path):
    root, review_path = Path(root).resolve(), Path(review_path).resolve()
    output_names = (
        "recovered-operation.json",
        "recovered-results.json",
        "recovered-audit.md",
    )
    if any((root / name).exists() for name in output_names):
        raise FileExistsError(
            "recovery already attempted; outputs are never overwritten"
        )
    original_path = root / "parallel-operation.json"
    original, review = read(original_path), read(review_path)
    code = Path(__file__).parent
    expected = {
        "accepted": True,
        "approved_protocol": PROTOCOL,
        "original_operation_sha256": digest(original_path),
        "original_controller_sha256": original["controller_sha256"],
        "finalizer_sha256": digest(__file__),
        "controller_sha256": digest(code / "sasrec_parallel.py"),
        "audit_sha256": digest(code / "sasrec_audit.py"),
    }
    if (
        original.get("status") != "failed"
        or "FileNotFoundError" not in original.get("error", "")
        or "task-eval.json" not in original.get("error", "")
        or any(review.get(k) != v for k, v in expected.items())
        or review.get("blocking_findings") != []
    ):
        raise ValueError("recovery review or original visibility failure is not bound")
    original_code = root / "controller/scripts"
    if digest(original_code / "sasrec_parallel.py") != original["controller_sha256"]:
        raise ValueError("retained controller changed")
    native = load_module(
        original_code / "sasrec_parallel.py", "sasrec_recovery_original"
    )
    audit = load_module(code / "sasrec_audit.py", "sasrec_recovery_audit")
    frozen = read(root / "parallel-frozen-selection.json")
    if (
        len(frozen["runs"]) != 15
        or len({r["run_id"] for r in frozen["runs"]}) != 15
        or {(r["mode"], r["lambda"], r["seed"], r["graph"]) for r in frozen["runs"]}
        != audit.expected_arms()
    ):
        raise ValueError(
            "recovery requires exactly fifteen predeclared frozen checkpoints"
        )
    before = snapshot(root, original, frozen)
    validate_health(root, original, frozen, native)
    state = copy.deepcopy(original)
    accounting_evidence = []
    if len(state["phases"]) != 2 or set(state["owned_arrays"]) != {
        p["job_id"] for p in state["phases"]
    }:
        raise ValueError("recovery requires exactly the owned fit and eval arrays")
    for phase in state["phases"]:
        if not re.fullmatch(r"\d+", phase["job_id"]):
            raise ValueError("invalid accounting job ID")
        argv = [
            "sacct",
            "--jobs",
            phase["job_id"],
            "--array",
            "--noheader",
            "--parsable2",
            "--format=JobID%100,State,ExitCode",
        ]
        result = subprocess.run(
            argv, check=True, capture_output=True, text=True, timeout=30
        )
        if not native.accounting(result.stdout, phase["job_id"], 15):
            raise ValueError("accounting does not prove all fifteen tasks completed")
        accounting_evidence.append(
            {"command": argv, "stdout": result.stdout, "exit_code": result.returncode}
        )
    state.update(
        status="finished", exit_code=0, completed_arrays=list(state["owned_arrays"])
    )
    state["recovery"] = {
        **expected,
        "review_sha256": digest(review_path),
        "review_path": str(review_path),
        "original_audit_sha256": digest(root / "audit.md"),
        "original_error": original["error"],
        "recovered_at": datetime.now(UTC).isoformat(),
        "accounting": accounting_evidence,
        "retained_artifact_sha256": before,
        "no_training_or_evaluation_rerun": True,
        "review_status": "pending",
    }
    # Validate lineage before creating any recovery outputs.
    audit.verify_lineage(root, state, frozen, recovery=True)
    operation_path = root / "recovered-operation.json"
    with operation_path.open("x", encoding="utf-8") as stream:
        stream.write("{}\n")
    try:
        if not audit.write_audit(
            root, root / "recovered-audit.md", state, recovery=True
        ):
            raise ValueError(
                "recovery audit failed; no recovered results may be reported"
            )
        if snapshot(root, original, frozen) != before:
            raise ValueError("retained evidence changed during recovery")
        results = []
        for fit in frozen["runs"]:
            directory = root / "runs" / fit["run_id"]
            results.append(
                {
                    **read(directory / "evaluation-config.json"),
                    "metrics": read(directory / "test-metrics.json"),
                }
            )
        with (root / "recovered-results.json").open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(results, indent=2, allow_nan=False) + "\n")
        state["recovery"]["results_sha256"] = digest(root / "recovered-results.json")
        state["recovery"]["audit_output_sha256"] = digest(root / "recovered-audit.md")
    except BaseException as error:
        state.update(status="failed", exit_code=1)
        state["recovery"]["error"] = f"{type(error).__name__}: {error}"
        audit_output = root / "recovered-audit.md"
        if audit_output.exists():
            audit_output.write_text(
                "# SASRec recovery failed\n\nNo new results may be reported. "
                + state["recovery"]["error"]
                + "\n\nThe original failed operation and audit remain unchanged.\n",
                encoding="utf-8",
            )
        raise
    finally:
        save(operation_path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    finalize(args.artifact_root, args.review)


if __name__ == "__main__":
    main()
