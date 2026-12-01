"""Bounded development comparison of SASRec neighbourhood objectives.

Each fit runs in a separate process. Validation selects settings and checkpoints.
All selected checkpoint hashes are frozen before the first test evaluation.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import secrets
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

EXPERIMENT = "007-sasrec-profile"
RAW_SHA256 = "e3ae8a3f0d70bf63242a49539a8847d30216a3aa2938c049c7f43d0473fef1bc"
ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODES = ("plain", "residual", "static", "query", "target")
LAMBDAS = (0.001, 0.01, 0.1)


def now():
    return datetime.now(UTC).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def event(stage, **values):
    print(json.dumps({"time": now(), "stage": stage, **values}), flush=True)


def prepare(root, raw, device):
    """Use only exact chronological TRAIN pairs for text and graph inputs."""
    import numpy as np
    import torch

    from recsysup.data.amazon_magazine import latest_per_pair, load_reviews
    from recsysup.data.profile_cache import shuffle_profiles
    from recsysup.data.sequential import prepare_sequential
    from recsysup.data.text_profiles import (
        ENCODER,
        FrozenEncoder,
        aggregate_profiles,
        cosine_neighbours,
        training_texts,
    )

    root = Path(root)
    if digest(raw) != RAW_SHA256:
        raise ValueError("unexpected raw Instruments checksum")
    directory = root / "preparation"
    directory.mkdir(parents=True, exist_ok=True)
    benchmark = prepare_sequential(Path(raw), directory / "split")
    if (directory / "audit.json").exists():
        audit = read(directory / "audit.json")
        if audit["split_manifest_sha256"] != benchmark.manifest_sha256:
            raise ValueError("cached preparation split changed")
        if (
            audit["encoder_revision"] != ENCODER_REVISION
            or audit["raw_sha256"] != RAW_SHA256
        ):
            raise ValueError("cached preparation recipe changed")
        for name, checksum in audit["files"].items():
            if digest(directory / name) != checksum:
                raise ValueError(f"cached preparation changed: {name}")
        event("preparation-reused", split_manifest_sha256=benchmark.manifest_sha256)
        return
    pairs = {
        (str(benchmark.user_tokens[u]), str(benchmark.item_tokens[i]))
        for u, items in benchmark.train.items()
        for i in items
    }
    event("encode-start", train_pairs=len(pairs))
    reviews = training_texts(Path(raw), pairs)
    encoder = FrozenEncoder(
        revision=ENCODER_REVISION, device=device, cache_dir=root / "encoder-cache"
    )
    last = [time.monotonic()]

    def progress(done, total):
        if time.monotonic() - last[0] > 30 or done == total:
            event("encode", done=done, total=total)
            last[0] = time.monotonic()

    profiles, counts = aggregate_profiles(
        reviews,
        benchmark.user_tokens.tolist(),
        encoder,
        batch_size=128,
        progress=progress,
    )
    del encoder
    if device == "cuda":
        torch.cuda.empty_cache()
    np.savez_compressed(
        directory / "profiles.npz",
        profiles=profiles,
        counts=counts,
        user_tokens=benchmark.user_tokens,
    )
    shuffled, shuffled_counts, permutation = shuffle_profiles(profiles, counts, seed=11)
    np.savez_compressed(
        directory / "permutation.npz", source_index_for_target=permutation
    )
    for label, values in (("real", profiles), ("shuffled", shuffled)):
        event("graph-start", graph=label)
        indices, weights = cosine_neighbours(values, k=20)
        np.savez_compressed(
            directory / f"{label}-graph.npz",
            indices=indices,
            weights=weights,
            user_tokens=benchmark.user_tokens,
        )
    # Quantify limitations without using heldout review text for model inputs.
    rows = {(r.user, r.item): r for r in latest_per_pair(load_reviews(Path(raw)))}
    tied_users = tied_valid = tied_test = 0
    train_items = {i for history in benchmark.train.values() for i in history}
    for user, history in benchmark.train.items():
        token = str(benchmark.user_tokens[user])
        items = history + [benchmark.valid[user], benchmark.test[user]]
        times = [rows[token, str(benchmark.item_tokens[i])].time for i in items]
        tied_users += int(len(set(times)) < len(times))
        tied_valid += int(times[-3] == times[-2])
        tied_test += int(times[-2] == times[-1])
    files = ["profiles.npz", "permutation.npz", "real-graph.npz", "shuffled-graph.npz"]
    audit = {
        "created_at": now(),
        "raw_sha256": RAW_SHA256,
        "split_manifest_sha256": benchmark.manifest_sha256,
        "encoder": ENCODER,
        "encoder_revision": ENCODER_REVISION,
        "users": len(benchmark.train),
        "items": len(benchmark.item_tokens) - 1,
        "train_pairs": len(pairs),
        "encoded_train_reviews": len(reviews),
        "profiled_users": int((counts > 0).sum()),
        "shuffle_seed": 11,
        "users_with_timestamp_ties": tied_users,
        "valid_boundary_ties": tied_valid,
        "test_boundary_ties": tied_test,
        "valid_targets_without_train_support": sum(
            i not in train_items for i in benchmark.valid.values()
        ),
        "test_targets_without_train_support": sum(
            i not in train_items for i in benchmark.test.values()
        ),
        "files": {name: digest(directory / name) for name in files},
        "features_boundary": "exact chronological TRAIN pairs only",
        "temporal_scope": "retrospective per-user transductive; not event-time causal",
    }
    if not np.array_equal(np.sort(counts), np.sort(shuffled_counts)):
        raise ValueError("shuffle changed profile count distribution")
    save(directory / "audit.json", audit)
    event("preparation-complete", **audit)


def load_native(config, output):
    import numpy as np
    import torch

    from recsysup.data.sequential import load_recbole_sequential, prepare_sequential
    from recsysup.training.ranking import seed_everything
    from recsysup.training.sasrec import SASRecSettings

    preparation = Path(config["artifact_root"]) / "preparation"
    audit = read(preparation / "audit.json")
    for name, checksum in audit["files"].items():
        if digest(preparation / name) != checksum:
            raise ValueError(f"preparation changed: {name}")
    benchmark = prepare_sequential(Path(config["raw_path"]), preparation / "split")
    if benchmark.manifest_sha256 != audit["split_manifest_sha256"]:
        raise ValueError("split manifest changed")
    # RecBole rewrites CUDA_VISIBLE_DEVICES from gpu_id during Config creation.
    # Preserve Slurm's physical GPU allocation while native.config["device"]
    # continues to address the visible GPU by its logical CUDA index.
    visible_before = os.environ.get("CUDA_VISIBLE_DEVICES")
    device = config["device"]
    slurm_cuda = device.startswith("cuda") and bool(os.environ.get("SLURM_JOB_ID"))
    if slurm_cuda:
        if not re.fullmatch(
            r"(?:[0-9]+|GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})",
            visible_before or "",
        ):
            raise ValueError("Slurm CUDA_VISIBLE_DEVICES must identify exactly one GPU")
        device = f"cuda:{visible_before}"
    settings = SASRecSettings(
        seed=config["seed"],
        device=device,
        epochs=config["epochs"],
        patience=config["patience"],
        eval_batch_size=262144,
        similarity_weight=config["lambda"],
    )
    seed_everything(config["seed"])
    native = load_recbole_sequential(benchmark, Path(output) / "recbole-data", settings)
    visible_after = os.environ.get("CUDA_VISIBLE_DEVICES")
    save(
        Path(output) / "device-binding.json",
        {
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "requested_device": config["device"],
            "settings_device": settings.device,
            "cuda_visible_devices_before": visible_before,
            "cuda_visible_devices_after": visible_after,
            "native_gpu_id": native.config["gpu_id"],
            "logical_device": str(native.config["device"]),
        },
    )
    if slurm_cuda and visible_after != visible_before:
        raise RuntimeError("RecBole changed the Slurm CUDA_VISIBLE_DEVICES allocation")
    native.config["neighbour_mode"] = config["mode"]
    native.config["similarity_weight"] = config["lambda"]
    if config["mode"] == "plain":
        from recsysup.models.sasrec import SASRec

        model = SASRec(native.config, native.dataset)
    else:
        from recsysup.models.sasrec_neighbour import NeighbourSASRec

        model = NeighbourSASRec(native.config, native.dataset)
    model = model.to(native.config["device"])
    if config["mode"] in ("static", "query", "target"):
        with np.load(
            preparation / f"{config['graph']}-graph.npz", allow_pickle=False
        ) as data:
            tokens = data["user_tokens"].tolist()
            old = {str(token): i for i, token in enumerate(tokens)}
            rows = np.array(
                [old[str(token)] for token in native.user_tokens[1:]], dtype=np.int64
            )
            # RecBole spells PAD differently. Treat only the explicit zero row specially.
            rows = np.r_[0, rows]
            inverse = np.empty(len(rows), dtype=np.int64)
            inverse[rows] = np.arange(len(rows))
            indices, weights = inverse[data["indices"][rows]], data["weights"][rows]
            model.set_neighbours(indices, weights)
        sequences = torch.zeros(
            (len(native.user_tokens), settings.max_length), dtype=torch.long
        )
        lengths = torch.zeros(len(native.user_tokens), dtype=torch.long)
        for user, history in native.train.items():
            context = history[-settings.max_length :]
            sequences[user, : len(context)] = torch.tensor(context)
            lengths[user] = len(context)
        model.set_train_contexts(sequences, lengths)
    # Constructors with user residuals consume additional RNG. Start all training
    # streams at the same seed after construction and external-buffer loading.
    seed_everything(config["seed"])
    return native, model


def worker(config_path, evaluate_only=False):
    import torch

    from recsysup.training.engine import evaluate, fit_model, load_checkpoint

    config = read(config_path)
    output = Path(config_path).parent
    source = Path(__file__).resolve().parents[3]
    manifest = read(Path(config["artifact_root"]) / "source-manifest.json")
    for name, checksum in manifest["files"].items():
        if digest(source / name) != checksum:
            raise ValueError(f"source changed after snapshot: {name}")
    native, model = load_native(config, output)
    if evaluate_only:
        if digest(output / "best.pt") != config["frozen_checkpoint_sha256"]:
            raise ValueError("selected checkpoint changed")
        load_checkpoint(output / "best.pt", model, native)
        metrics = evaluate(
            model, native, split="test", output_path=output / "test-topk.jsonl"
        )
        save(output / "test-metrics.json", metrics)
        event("test-complete", run_id=config["run_id"], metrics=metrics)
        return
    initial = {name: value.detach().clone() for name, value in model.named_parameters()}
    record = {
        **config,
        "status": "running",
        "started_at": now(),
        "review_status": "pending",
    }
    save(output / "run.json", record)
    try:

        def progress(metrics):
            event("epoch", run_id=config["run_id"], **metrics)

        result = fit_model(
            native,
            model,
            output,
            on_epoch=progress,
            max_seconds=config["max_seconds"],
            evaluate_test=False,
        )
        changes = {
            name: float((value.detach() - initial[name]).abs().max().cpu())
            for name, value in model.named_parameters()
        }
        if not all(torch.isfinite(value).all() for value in model.parameters()):
            raise FloatingPointError("nonfinite parameters")
        if changes["item_embedding.weight"] <= 0 or not any(
            v > 0 for k, v in changes.items() if k.startswith("trm_encoder.")
        ):
            raise AssertionError("SASRec parameters did not update")
        if (
            config["mode"] in ("residual", "static")
            and changes["user_embedding.weight"] <= 0
        ):
            raise AssertionError("residual user parameters did not update")
        before = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
        load_checkpoint(output / "best.pt", model, native)
        if any(
            not torch.equal(value, before[name])
            for name, value in model.state_dict().items()
        ):
            raise AssertionError("checkpoint restore differs")
        record.update(
            status="finished",
            exit_code=0,
            result=result,
            parameter_max_changes=changes,
            checkpoint_restore_exact=True,
            checkpoint_sha256=digest(output / "best.pt"),
        )
    except BaseException as error:
        record.update(
            status="failed", exit_code=1, error=f"{type(error).__name__}: {error}"
        )
        (output / "error.log").write_text(traceback.format_exc())
        raise
    finally:
        record["ended_at"] = now()
        save(output / "run.json", record)


def run_process(config, deadline):
    output = Path(config["artifact_root"]) / "runs" / config["run_id"]
    output.mkdir(parents=True, exist_ok=False)
    save(output / "config.json", config)
    command = [
        sys.executable,
        "-u",
        "-m",
        __spec__.name,
        "--worker-config",
        str(output / "config.json"),
    ]
    save(output / "command.json", {"argv": command})
    timeout = min(config["max_seconds"] + 180, deadline - time.time())
    if timeout <= 0:
        raise TimeoutError("experiment deadline reached")
    with (output / "process.log").open("w") as log:
        result = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False
        )
    if result.returncode:
        raise RuntimeError(
            f"run failed: {config['run_id']}; see {output / 'process.log'}"
        )
    record = read(output / "run.json")
    if record["status"] != "finished" or any(
        k.startswith("test/") for k in record["result"]["metrics"]
    ):
        raise ValueError("fit did not produce validation-only completion")
    return record


def orchestrate(args):
    root = args.artifact_root.resolve()
    operation_path = root / (
        "pilot-operation.json" if args.pilot_only else "operation.json"
    )
    if operation_path.exists():
        raise FileExistsError("operation already exists; inspect before restart")
    deadline = min(
        time.time() + args.max_seconds,
        datetime.fromisoformat(args.deadline_utc).timestamp(),
    )
    operation = {
        "status": "preparing",
        "started_at": now(),
        "deadline_utc": datetime.fromtimestamp(deadline, UTC).isoformat(),
        "runs": [],
        "run_class": "development",
        "wandb_mode": "disabled",
        "source_manifest_sha256": digest(root / "source-manifest.json"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    save(operation_path, operation)
    try:
        prepare(root, args.raw_path, args.device)
        audit = read(root / "preparation/audit.json")
        save(
            root / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "packages": {
                    d.metadata["Name"]: d.version
                    for d in importlib.metadata.distributions()
                },
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "command": sys.argv,
            },
        )

        def fit(mode, weight, seed, graph="real", pilot=False):
            if time.time() + 180 > deadline:
                raise TimeoutError("insufficient budget for another fit")
            config = {
                "experiment_id": EXPERIMENT,
                "run_id": secrets.token_hex(6),
                "run_class": "development",
                "mode": mode,
                "lambda": weight,
                "seed": seed,
                "graph": graph,
                "pilot": pilot,
                "epochs": 2 if pilot else 150,
                "patience": 8,
                "max_seconds": 600 if pilot else 1800,
                "device": args.device,
                "raw_path": str(args.raw_path.resolve()),
                "artifact_root": str(root),
                "attempt": 1,
                "source_manifest_sha256": operation["source_manifest_sha256"],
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
            config["config_hash"] = hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()
            ).hexdigest()
            event("fit-start", **config)
            operation["runs"].append(config)
            save(operation_path, operation)
            record = run_process(config, deadline)
            event(
                "fit-complete",
                run_id=config["run_id"],
                metrics=record["result"]["metrics"],
            )
            return record

        operation["status"] = "pilot"
        save(operation_path, operation)
        # A separate pilot allocation permits inspection before full training.
        if args.skip_pilot:
            pilot = read(root / "pilot-operation.json")
            if (
                pilot["status"] != "pilot-finished"
                or pilot["source_manifest_sha256"]
                != operation["source_manifest_sha256"]
            ):
                raise ValueError("a successful same-source pilot is required")
            if {r["mode"] for r in pilot["runs"]} != set(MODES):
                raise ValueError("pilot did not exercise every mode")
            for config in pilot["runs"]:
                output = root / "runs" / config["run_id"]
                record = read(output / "run.json")
                if (
                    record["status"] != "finished"
                    or not record["checkpoint_restore_exact"]
                    or (output / "test-topk.jsonl").exists()
                ):
                    raise ValueError("pilot verification failed")
        else:
            for mode in MODES:
                fit(mode, 0 if mode in ("plain", "residual") else 0.01, 0, pilot=True)
        if args.pilot_only:
            operation.update(status="pilot-finished", exit_code=0)
            return
        operation["status"] = "validation-search"
        save(operation_path, operation)
        runs = [fit("plain", 0, 0), fit("residual", 0, 0)]
        baseline = {r["mode"]: r for r in runs}
        choices = {}
        for mode in ("static", "query", "target"):
            candidates = [fit(mode, value, 0) for value in LAMBDAS]
            runs.extend(candidates)
            best = max(
                candidates,
                key=lambda r: (r["result"]["metrics"]["valid/ndcg@10"], -r["lambda"]),
            )
            control = baseline["residual" if mode == "static" else "plain"]
            choices[mode] = {
                "positive_lambda": best["lambda"],
                "positive_run_id": best["run_id"],
                "zero_control_run_id": control["run_id"],
                "positive_beats_zero": best["result"]["metrics"]["valid/ndcg@10"]
                > control["result"]["metrics"]["valid/ndcg@10"],
            }
            positive_wins = choices[mode]["positive_beats_zero"]
            choices[mode]["selected_lambda"] = best["lambda"] if positive_wins else 0.0
            choices[mode]["selected_run_id"] = (
                best["run_id"] if positive_wins else control["run_id"]
            )
            choices[mode]["positive_role"] = (
                "selected" if positive_wins else "positive-regularization-diagnostic"
            )
        save(
            root / "selection.json",
            {
                "selected_at": now(),
                "metric": "valid/ndcg@10",
                "choices": choices,
                "zero_wins_ties": True,
            },
        )
        operation["status"] = "seed-replication"
        save(operation_path, operation)
        selected = [baseline["plain"], baseline["residual"]]
        selected.extend(
            next(r for r in runs if r["run_id"] == choices[m]["positive_run_id"])
            for m in choices
        )
        for seed in (1, 2):
            for mode in MODES:
                selected.append(
                    fit(
                        mode,
                        0
                        if mode in ("plain", "residual")
                        else choices[mode]["positive_lambda"],
                        seed,
                    )
                )
        for mode in ("static", "query", "target"):
            for seed in (0, 1, 2):
                selected.append(
                    fit(mode, choices[mode]["positive_lambda"], seed, graph="shuffled")
                )
        # All choices and checkpoint hashes are fixed before any TEST scores exist.
        frozen = [
            {
                "run_id": r["run_id"],
                "checkpoint_sha256": r["checkpoint_sha256"],
                "mode": r["mode"],
                "graph": r["graph"],
                "seed": r["seed"],
                "lambda": r["lambda"],
            }
            for r in selected
        ]
        save(root / "frozen-selection.json", {"frozen_at": now(), "runs": frozen})
        operation["status"] = "test-evaluation"
        save(operation_path, operation)
        results = []
        for row in frozen:
            if time.time() + 30 >= deadline:
                raise TimeoutError("experiment deadline during test evaluation")
            output = root / "runs" / row["run_id"]
            config = read(output / "config.json")
            config["frozen_checkpoint_sha256"] = row["checkpoint_sha256"]
            save(output / "evaluation-config.json", config)
            command = [
                sys.executable,
                "-u",
                "-m",
                __spec__.name,
                "--evaluate-config",
                str(output / "evaluation-config.json"),
            ]
            with (output / "evaluation.log").open("w") as log:
                subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=min(600, deadline - time.time()),
                    check=True,
                )
            results.append({**row, **read(output / "test-metrics.json")})
            save(root / "results.json", results)
        operation["status"] = "finished"
        operation["exit_code"] = 0
    except BaseException as error:
        operation.update(
            status="failed", exit_code=1, error=f"{type(error).__name__}: {error}"
        )
        (root / "error.log").write_text(traceback.format_exc())
        raise
    finally:
        operation["ended_at"] = now()
        save(operation_path, operation)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-config", type=Path)
    parser.add_argument("--evaluate-config", type=Path)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--skip-pilot", action="store_true")
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--raw-path", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-seconds", type=int, default=21600)
    parser.add_argument("--deadline-utc", default="2026-12-01T03:42:35+00:00")
    args = parser.parse_args(argv)
    if args.pilot_only and args.skip_pilot:
        parser.error("pilot-only and skip-pilot are incompatible")
    if args.worker_config:
        worker(args.worker_config)
    elif args.evaluate_config:
        worker(args.evaluate_config, evaluate_only=True)
    else:
        if args.artifact_root is None or args.raw_path is None:
            parser.error("artifact-root and raw-path required")
        orchestrate(args)


if __name__ == "__main__":
    main()
