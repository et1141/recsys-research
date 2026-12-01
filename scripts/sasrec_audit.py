"""Independent, stdlib-only audit of frozen SASRec TEST prediction exports."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime
from pathlib import Path

EXPECTED_USERS = 20157


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def recompute(path, cutoffs=(5, 10, 20), cohort=None):
    """Macro-average binary ranking metrics; ignore exported per-user metrics."""
    totals = {
        f"test/{name}@{k}": []
        for k in cutoffs
        for name in ("ndcg", "recall", "hitrate", "mrr")
    }
    users, labels = set(), {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            user = row["user_id"]
            ranked, relevant = row["top_items"], row["relevant_items"]
            if (
                user in users
                or not relevant
                or len(set(ranked)) != len(ranked)
                or len(set(relevant)) != len(relevant)
            ):
                raise ValueError("duplicate user/item or empty relevant set")
            if cohort is not None:
                expected_labels, masks, catalog = cohort
                if (
                    user not in expected_labels
                    or relevant != [expected_labels[user]]
                    or len(ranked) != 20
                    or any(
                        item not in catalog or item in masks[user] for item in ranked
                    )
                ):
                    raise ValueError(
                        "TEST cohort, label, catalog, top20 or history mask differs"
                    )
            users.add(user)
            labels[user] = sorted(relevant)
            relevant = set(relevant)
            for k in cutoffs:
                ranks = [i + 1 for i, item in enumerate(ranked[:k]) if item in relevant]
                ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
                values = {
                    "ndcg": sum(1 / math.log2(r + 1) for r in ranks) / ideal,
                    "recall": len(ranks) / len(relevant),
                    "hitrate": float(bool(ranks)),
                    "mrr": 1 / ranks[0] if ranks else 0.0,
                }
                for name, value in values.items():
                    totals[f"test/{name}@{k}"].append(value)
    if cohort is not None and users != set(cohort[0]):
        raise ValueError("TEST export does not cover the exact split cohort")
    if not users:
        raise ValueError("empty TEST export")
    return {key: statistics.mean(values) for key, values in totals.items()}, labels


def expected_arms():
    return {
        (mode, 0 if mode == "plain" else 0.01, seed, graph)
        for seed in (0, 1, 2)
        for mode, graph in (
            ("plain", "real"),
            ("query", "real"),
            ("query", "shuffled"),
            ("target", "real"),
            ("target", "shuffled"),
        )
    }


def load_cohort(root, state):
    preparation = root / "preparation"
    audit_path = preparation / "audit.json"
    if sha256(audit_path) != state["preparation_audit_sha256"]:
        raise ValueError("preparation audit changed")
    audit = read(audit_path)
    split = preparation / "split"
    if sha256(split / "manifest.json") != audit["split_manifest_sha256"]:
        raise ValueError("split manifest changed")
    manifest = read(split / "manifest.json")
    for name, checksum in manifest["outputs"].items():
        if Path(name).name != name or sha256(split / name) != checksum:
            raise ValueError("split file changed")
    for name, checksum in audit["files"].items():
        if Path(name).name != name or sha256(preparation / name) != checksum:
            raise ValueError("preparation input changed")
    masks, labels, catalog = {}, {}, set()
    for phase in ("train", "valid", "test"):
        with (split / f"{phase}.inter").open(encoding="utf-8") as stream:
            phase_users = set()
            for row in csv.DictReader(stream, delimiter="\t"):
                user, item = row["user_id:token"], row["item_id:token"]
                catalog.add(item)
                if phase != "train" and user in phase_users:
                    raise ValueError("duplicate heldout split user")
                phase_users.add(user)
                if phase == "train":
                    masks.setdefault(user, set()).add(item)
                elif user not in masks:
                    raise ValueError("heldout user absent from TRAIN")
                elif phase == "valid":
                    masks[user].add(item)
                else:
                    if item in masks[user]:
                        raise ValueError("TEST label overlaps history")
                    labels[user] = item
            if phase != "train" and phase_users != set(masks):
                raise ValueError("heldout cohort differs from TRAIN")
    if (
        len(labels) != EXPECTED_USERS
        or manifest["users"] != EXPECTED_USERS
        or audit["users"] != EXPECTED_USERS
    ):
        raise ValueError("expected exactly 20157 retained TEST users")
    return labels, masks, catalog


def verify_lineage(root, state, frozen, *, recovery=False):
    if state["protocol"] != "sasrec007-overnight-v1":
        raise ValueError("wrong audit protocol")
    native = root / "source-manifest.json"
    if sha256(native) != state["native_source_manifest_sha256"]:
        raise ValueError("native source manifest changed")
    for name, checksum in read(native)["files"].items():
        path = (root / "source" / name).resolve()
        if (
            not path.is_relative_to((root / "source").resolve())
            or sha256(path) != checksum
        ):
            raise ValueError("native source changed")
    code_root = root / "controller/scripts" if recovery else Path(__file__).parent
    controller_hash = sha256(code_root / "sasrec_parallel.py")
    audit_hash = sha256(code_root / "sasrec_audit.py")
    if recovery:
        origin = root / "parallel-operation.json"
        lineage = state["recovery"]
        if (
            sha256(origin) != lineage["original_operation_sha256"]
            or read(origin).get("status") != "failed"
            or lineage["audit_sha256"] != sha256(__file__)
        ):
            raise ValueError(
                "recovery is not bound to retained failed operation and audit"
            )
        expected_state = read(origin)
        expected_state.update(
            status="finished",
            exit_code=0,
            completed_arrays=list(expected_state["owned_arrays"]),
        )
        if {k: v for k, v in state.items() if k != "recovery"} != expected_state:
            raise ValueError("recovery changed original operation provenance")
        recovery_review = read(lineage["review_path"])
        if (
            sha256(lineage["review_path"]) != lineage["review_sha256"]
            or recovery_review.get("accepted") is not True
            or recovery_review.get("approved_protocol")
            != "sasrec007-readonly-finalize-v1"
            or recovery_review.get("audit_sha256") != sha256(__file__)
            or recovery_review.get("original_operation_sha256") != sha256(origin)
            or recovery_review.get("blocking_findings") != []
        ):
            raise ValueError("recovery audit is not independently reviewed")
    if state["controller_sha256"] != controller_hash:
        raise ValueError("controller changed")
    selection = root / "parallel-selection.json"
    if (
        frozen["selection_sha256"] != sha256(selection)
        or read(selection)["selection_rule"] != "predeclared-no-search"
        or frozen["native_source_manifest_sha256"] != sha256(native)
    ):
        raise ValueError("freeze or predeclared selection differs")
    if (
        state["deadline"] - datetime.fromisoformat(state["started_at"]).timestamp()
        > 43200
    ):
        raise ValueError("controller exceeds twelve-hour budget")
    frozen_ids = {row["run_id"] for row in frozen["runs"]}
    manifests = {}
    for phase in state["phases"]:
        path = Path(phase["manifest"])
        if sha256(path) != phase["sha256"]:
            raise ValueError("phase manifest changed")
        manifest = read(path)
        kind = manifest["phase"]
        if (
            len(manifest["rows"]) != 15
            or {row["run_id"] for row in manifest["rows"]} != frozen_ids
        ):
            raise ValueError("phase does not contain exactly the fifteen frozen runs")
        if kind in manifests:
            raise ValueError("duplicate phase")
        if (
            phase["job_id"] not in state["completed_arrays"]
            or manifest["protocol"] != state["protocol"]
            or manifest["artifact_root"] != str(root)
            or manifest["controller_sha256"] != controller_hash
            or manifest["review_sha256"] != state["review_sha256"]
            or manifest["preparation_audit_sha256"] != state["preparation_audit_sha256"]
            or manifest["native_source_manifest_sha256"] != sha256(native)
            or manifest["stop_timestamp"] != state["deadline"]
        ):
            raise ValueError("phase lineage differs from operation")
        review_path = Path(manifest["review_path"])
        review = read(review_path)
        required = {
            "accepted": True,
            "approved_protocol": state["protocol"],
            "controller_sha256": controller_hash,
            "audit_sha256": audit_hash,
            "native_source_manifest_sha256": sha256(native),
            "max_concurrent_gpus": 4,
            "epochs": 150,
            "fits": 15,
            "patience": 8,
            "max_seconds_per_fit": 10800,
            "controller_max_seconds": 43200,
            "no_tuning": True,
            "deadline_utc": manifest["deadline_utc"],
        }
        if (
            sha256(review_path) != state["review_sha256"]["parallel"]
            or any(review.get(k) != v for k, v in required.items())
            or {tuple(arm) for arm in review["arms"]} != expected_arms()
        ):
            raise ValueError("review does not bind audit and protocol")
        if kind == "eval" and (
            manifest["freeze_sha256"] != sha256(root / "parallel-frozen-selection.json")
            or manifest["selection_sha256"] != sha256(selection)
        ):
            raise ValueError("evaluation was not bound to freeze")
        manifests[kind] = manifest, sha256(path)
    if set(manifests) != {"fit", "eval"}:
        raise ValueError("missing completed fit/eval phases")
    return manifests


def write_audit(root, output, state=None, *, recovery=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output != root / ("recovered-audit.md" if recovery else "audit.md"):
        raise ValueError("audit output must be the explicit artifact-root audit.md")
    state = state or read(root / "parallel-operation.json")
    lines = [
        "# SASRec overnight development audit",
        "",
        "Development evidence. Independent scientific review is pending.",
        "",
        (
            "Protocol: five fixed arms, seeds 0/1/2, no tuning. Maximum 150 epochs, "
            "patience 8, 10,800 seconds per fit, four concurrent GPU workers. "
            "The controller budget is 12 hours including queue time."
        ),
        "",
    ]
    if recovery:
        lines += [
            "Recovery validates retained completed fits and TEST exports after a controller "
            "file-visibility failure. No training or evaluation was rerun. The original "
            "failed operation and audit remain unchanged. Original operation SHA256: "
            + state["recovery"]["original_operation_sha256"]
            + ".",
            "",
        ]
    problems, rows = [], []
    freeze_path = root / "parallel-frozen-selection.json"
    freeze = read(freeze_path) if freeze_path.exists() else {}
    frozen = freeze.get("runs", [])
    cohort, manifests = None, None
    if state.get("status") == "finished":
        try:
            cohort = load_cohort(root, state)
            manifests = verify_lineage(root, state, freeze, recovery=recovery)
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(
                f"Audit provenance/cohort check: {type(error).__name__}: {error}"
            )
    expected = {
        (mode, graph, seed)
        for seed in (0, 1, 2)
        for mode, graph in (
            ("plain", "real"),
            ("query", "real"),
            ("query", "shuffled"),
            ("target", "real"),
            ("target", "shuffled"),
        )
    }
    identities = [(r["mode"], r["graph"], r["seed"]) for r in frozen]
    if len(identities) != 15 or set(identities) != expected:
        problems.append("The complete 15-checkpoint freeze is missing or invalid.")
    reference_labels = None
    for fit in frozen:
        label = f"{fit['mode']}/{fit['graph']}/seed {fit['seed']}"
        directory = root / "runs" / fit["run_id"]
        try:
            if (
                sha256(directory / "best.pt") != fit["checkpoint_sha256"]
                or sha256(directory / "config.json") != fit["config_sha256"]
            ):
                raise ValueError("frozen checkpoint/configuration changed")
            task = read(directory / "task-eval.json")
            if task.get("status") != "finished" or task.get("exit_code") != 0:
                raise ValueError("TEST task did not finish successfully")
            config = read(directory / "config.json")
            original = {k: v for k, v in config.items() if k != "config_hash"}
            config_hash = hashlib.sha256(
                json.dumps(original, sort_keys=True).encode()
            ).hexdigest()
            if (
                config_hash != config["config_hash"]
                or (config["mode"], config["lambda"], config["seed"], config["graph"])
                not in expected_arms()
                or any(
                    config[k] != fit[k]
                    for k in ("mode", "lambda", "seed", "graph", "run_id")
                )
                or config["epochs"] != 150
                or config["patience"] != 8
                or config["max_seconds"] != 10800
                or config["run_class"] != "development"
                or config["parallel_protocol"] != "sasrec007-overnight-v1"
                or config["artifact_root"] != str(root)
                or config["source_manifest_sha256"]
                != state["native_source_manifest_sha256"]
                or config["controller_sha256"] != state["controller_sha256"]
                or config["split_manifest_sha256"]
                != read(root / "preparation/audit.json")["split_manifest_sha256"]
                or config["graph_sha256"]
                != sha256(root / "preparation" / f"{config['graph']}-graph.npz")
            ):
                raise ValueError("fitted configuration differs from fixed protocol")
            record = read(directory / "run.json")
            if (
                any(record.get(k) != v for k, v in config.items())
                or record.get("status") != "finished"
                or record.get("exit_code") != 0
                or record.get("checkpoint_restore_exact") is not True
                or record.get("checkpoint_sha256") != fit["checkpoint_sha256"]
            ):
                raise ValueError("fit record differs from frozen configuration")
            if manifests is None or cohort is None:
                raise ValueError(
                    "complete independent lineage/cohort evidence is unavailable"
                )
            for phase in ("fit", "eval"):
                manifest, manifest_hash = manifests[phase]
                submitted = [
                    row for row in manifest["rows"] if row["run_id"] == fit["run_id"]
                ]
                task = read(directory / f"task-{phase}.json")
                filename = "config.json" if phase == "fit" else "evaluation-config.json"
                if (
                    len(submitted) != 1
                    or Path(submitted[0]["config_path"]).resolve()
                    != directory / filename
                    or submitted[0]["config_sha256"] != sha256(directory / filename)
                    or task.get("status") != "finished"
                    or task.get("exit_code") != 0
                    or task.get("manifest_sha256") != manifest_hash
                    or task.get("config_sha256") != submitted[0]["config_sha256"]
                ):
                    raise ValueError(
                        "fit/evaluation task is not bound to submitted configuration"
                    )
            evaluation = read(directory / "evaluation-config.json")
            if evaluation != {
                **config,
                "frozen_checkpoint_sha256": fit["checkpoint_sha256"],
            }:
                raise ValueError("evaluation configuration differs from frozen fit")
            exported = read(directory / "test-metrics.json")
            metrics, labels = recompute(
                directory / "test-topk.jsonl", (5, 10, 20), cohort
            )
            if set(exported) != set(metrics) or any(
                not math.isfinite(exported[k]) or abs(exported[k] - v) > 1e-10
                for k, v in metrics.items()
            ):
                raise ValueError(
                    "independently recomputed metrics differ from native summary"
                )
            if reference_labels is None:
                reference_labels = labels
            elif labels != reference_labels:
                raise ValueError("TEST users or relevant labels differ across fits")
            record = read(directory / "run.json")
            epochs = record["result"]["epochs_completed"]
            fit = {
                **fit,
                "best_epoch": record["result"].get("best_epoch", "unrecorded"),
                "elapsed_seconds": record["result"].get(
                    "elapsed_seconds", "unrecorded"
                ),
            }
            rows.append((fit, metrics, epochs))
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"{label}: {type(error).__name__}: {error}")
    missing = expected - set(identities)
    problems.extend(
        f"Missing fit: {mode}/{graph}/seed {seed}."
        for mode, graph, seed in sorted(missing)
    )
    if state.get("status") != "finished":
        problems.append(
            f"Controller status: {state.get('status')}; {state.get('error', 'no completion evidence')}."
        )
    if problems:
        lines += [
            "## Incomplete: no new results",
            "",
            "No new comparison or aggregate metrics are reported.",
            "",
        ]
        lines += [f"- {problem}" for problem in problems]
        if (root / "runs").exists():
            for record_path in sorted((root / "runs").glob("*/task-fit.json")):
                record = read(record_path)
                if record.get("status") != "finished":
                    lines.append(
                        f"- Failed or unfinished fit {record_path.parent.name}: {record.get('error', record.get('status'))}"
                    )
    else:
        lines[2:2] = [
            (
                "All 15 fixed SASRec fits completed. The retained TEST cohort and prediction "
                "exports passed independent metric and provenance checks. These development "
                "comparisons remain pending independent final review; prior TEST exposure "
                "limits confirmatory interpretation."
            ),
            "",
        ]
        summary = [
            "## TEST NDCG@10 summary",
            "",
            "| Arm | Mean | Sample SD |",
            "| --- | ---: | ---: |",
        ]
        for mode, graph in sorted({(r[0]["mode"], r[0]["graph"]) for r in rows}):
            values = [
                r[1]["test/ndcg@10"]
                for r in rows
                if (r[0]["mode"], r[0]["graph"]) == (mode, graph)
            ]
            summary.append(
                f"| {mode}/{graph} | {statistics.mean(values):.8f} | {statistics.stdev(values):.8f} |"
            )
        lines[4:4] = summary + [""]
        lines += [
            "## Independently recomputed TEST metrics",
            "",
            (
                "Metrics are macro-averaged over users from top_items and relevant_items. "
                "Exported per-user metrics are not used. SD is the sample SD across three seeds."
            ),
            "",
        ]
        for fit, metrics, epochs in rows:
            lines.append(
                f"- {fit['mode']}/{fit['graph']}, seed {fit['seed']}, epochs {epochs}, best epoch {fit['best_epoch']}, elapsed seconds {fit['elapsed_seconds']}, epoch cap reached={epochs == 150}, best at cap={fit['best_epoch'] == 150}: "
                + "; ".join(
                    f"{key}={value:.8f}" for key, value in sorted(metrics.items())
                )
            )
        lines += ["", "## Means and sample standard deviations", ""]
        for mode, graph in sorted({(r[0]["mode"], r[0]["graph"]) for r in rows}):
            group = [
                r[1] for r in rows if (r[0]["mode"], r[0]["graph"]) == (mode, graph)
            ]
            lines.append(
                f"- {mode}/{graph}: "
                + "; ".join(
                    f"{key}={statistics.mean(r[key] for r in group):.8f} +/- "
                    f"{statistics.stdev(r[key] for r in group):.8f}"
                    for key in sorted(group[0])
                )
            )
        lines += [
            "",
            "## Paired seed differences",
            "",
            "Differences pair the same seed. Values are mean +/- sample SD over three seeds; no significance test is claimed.",
            "",
        ]
        indexed = {
            (fit["mode"], fit["graph"], fit["seed"]): metrics
            for fit, metrics, _ in rows
        }
        comparisons = [
            (f"{mode}/{graph} minus plain/real", (mode, graph), ("plain", "real"))
            for mode, graph in sorted({(r[0]["mode"], r[0]["graph"]) for r in rows})
            if mode != "plain"
        ]
        comparisons += [
            (f"{mode}: real minus shuffled", (mode, "real"), (mode, "shuffled"))
            for mode in ("query", "target")
        ]
        for label, left, right in comparisons:
            summaries = []
            for key in sorted(rows[0][1]):
                values = [
                    indexed[(*left, seed)][key] - indexed[(*right, seed)][key]
                    for seed in (0, 1, 2)
                ]
                summaries.append(
                    f"{key}={statistics.mean(values):+.8f} +/- {statistics.stdev(values):.8f}"
                )
            lines.append(f"- {label}: " + "; ".join(summaries))
    lines += [
        "",
        "## Limitations",
        "",
        (
            "These are development runs with W&B disabled, not official results, pending independent review. "
            "Prior quick-mode TEST exposure occurred before this extension; the heldout set is not "
            "a pristine confirmatory test. The fixed extension performs no tuning. Early stopping selects "
            "checkpoints on validation NDCG@10. Reaching the epoch cap does not establish "
            "convergence. Per-fit or controller deadlines can leave missing fits; missing values "
            "are never treated as zero. Queue time consumes the controller budget. "
            "Three seeds give a limited estimate of variability. No causal or statistical "
            "significance claim follows from these summaries."
        ),
        "",
    ]
    temporary = output.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(output)
    return not problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return 0 if write_audit(args.artifact_root, args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
