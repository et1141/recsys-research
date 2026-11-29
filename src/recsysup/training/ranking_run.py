"""Run one fixed baseline or text-similarity model with development provenance.

Usage: python -m recsysup.training.ranking_run --variant mf --max-seconds 3600
This entrypoint deliberately produces development results until official gates
and the new reduced-run protocol have been frozen.
"""

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import subprocess
import sys
import traceback
import zipfile
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import monotonic

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from recsysup.data.amazon_magazine import sha256
from recsysup.data.neighbour_threshold import threshold_neighbours
from recsysup.data.profile_cache import load_profile_cache, shuffle_profiles
from recsysup.data.text_profiles import (
    ENCODER,
    FrozenEncoder,
    aggregate_profiles,
    cosine_neighbours,
    training_texts,
)
from recsysup.tracking.provenance import environment, git_state, repository_root
from recsysup.training.lightgcn import (
    LightGCNSettings,
    load_lightgcn_benchmark,
    train_lightgcn,
)
from recsysup.training.ranking import (
    BPRSettings,
    load_benchmark,
    train_bpr,
    validate_neighbours,
)

ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SOURCE_PROFILE_PROTOCOL = "amazon-instruments-v2-draft"
PROTOCOL = "amazon-instruments-v4-recbole-draft"
TUNING_PROTOCOL = "amazon-instruments-v4-recbole-tuning-draft"
LIGHTGCN_EXPERIMENT = "006-lightgcn-profile-baseline"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def fixed_profile_graph(
    artifacts: Path, source_run: str, profiles: np.ndarray, expected_sha256: str
):
    """Reuse an immutable accepted graph after identity/structural checks.

    The caller first validates source acceptance and profile token alignment.
    Recomputing cosine top-k can change near ties across BLAS environments.
    """
    directory = artifacts / source_run
    if not (directory / "profiles.npz").is_file():
        directory = directory / source_run
    graph_path = directory / "neighbours.npz"
    digest = sha256(graph_path)
    if digest != expected_sha256:
        raise ValueError("profile source graph checksum mismatch")
    with np.load(graph_path, allow_pickle=False) as graph:
        indices, weights = graph["indices"].copy(), graph["weights"].copy()
    validate_neighbours(indices, weights, len(profiles))
    profiled = np.linalg.norm(profiles, axis=1) > 0
    if (
        indices.shape[1] != 20
        or np.any(weights[~profiled] != 0)
        or np.any(weights[~profiled[indices]] != 0)
    ):
        raise ValueError(
            "profile graph includes missing profiles or wrong neighbour count"
        )
    return (indices, weights), digest


def snapshot(root: Path, output: Path):
    """Preserve maintained source and protocol, including uncommitted new files."""
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        files = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            text=True,
        ).splitlines()
        for name in sorted(set(files)):
            path = root / name
            if path.is_file() and (
                name.startswith(("src/", "tests/", "docs/", "research/", ".agents/"))
                or name in {"pyproject.toml", "uv.lock", "AGENTS.md", ".python-version"}
            ):
                archive.write(path, name)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=[
            "mf",
            "mf-text",
            "mf-text-shuffled",
            "lightgcn",
            "lightgcn-profile",
            "lightgcn-profile-shuffled",
        ],
        required=True,
    )
    parser.add_argument("--profile-source-run")
    parser.add_argument("--profile-source-sha256")
    parser.add_argument("--profile-source-graph-sha256")
    parser.add_argument("--profile-threshold", type=float, default=0.0)
    parser.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument("--similarity-weight", type=float, default=0.01)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--max-seconds", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0, help="LightGCN training seed")
    parser.add_argument(
        "--n-layers", type=int, default=3, help="LightGCN propagation depth"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--encoder-device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--encoder-batch-size", type=int, default=8)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-id", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="skip test evaluation; diagnostic evidence only",
    )
    parser.add_argument(
        "--wandb", choices=["disabled", "online", "offline"], default="disabled"
    )
    args = parser.parse_args(argv)
    is_lightgcn = args.variant.startswith("lightgcn")
    is_baseline = args.variant in {"mf", "lightgcn"}
    is_shuffled = args.variant.endswith("-shuffled")
    if (
        not math.isfinite(args.profile_threshold)
        or not 0 <= args.profile_threshold <= 1
    ):
        parser.error("profile threshold must be finite and in [0, 1]")
    if "--profile-threshold" in [value.split("=")[0] for value in argv] and (
        not is_lightgcn or is_baseline
    ):
        parser.error("profile threshold applies only to LightGCN profile variants")
    if args.seed < 0 or args.n_layers < 0:
        parser.error("seed and layer count must be nonnegative")
    if not is_lightgcn and (args.seed != 0 or args.n_layers != 3):
        parser.error("seed and layer overrides apply only to LightGCN")
    if args.max_seconds < 1 or args.encoder_batch_size < 1:
        parser.error("budget and batch size must be positive")
    if args.shuffle_seed < 0:
        parser.error("shuffle seed must be nonnegative")
    if not math.isfinite(args.similarity_weight) or args.similarity_weight < 0:
        parser.error("similarity weight must be finite and nonnegative")
    if args.run_id is not None and re.fullmatch(r"[0-9a-f]{8}", args.run_id) is None:
        parser.error("run ID must contain exactly eight lowercase hexadecimal digits")
    if bool(args.profile_source_run) != bool(args.profile_source_sha256):
        parser.error("profile source requires both run and SHA256")
    if (
        is_shuffled or (is_lightgcn and not is_baseline)
    ) and not args.profile_source_run:
        parser.error("cached profile variants require source run and SHA256")
    if is_lightgcn and not is_baseline:
        if (
            not args.profile_source_graph_sha256
            or re.fullmatch(r"[0-9a-f]{64}", args.profile_source_graph_sha256) is None
        ):
            parser.error("LightGCN profiles require the source graph SHA256")
    elif args.profile_source_graph_sha256:
        parser.error("source graph SHA256 applies only to LightGCN profile variants")
    if is_baseline and args.profile_source_run:
        parser.error("profile source applies only to text variants")
    if not is_shuffled and args.shuffle_seed:
        parser.error("shuffle seed applies only to shuffled variants")
    protocol = (
        TUNING_PROTOCOL
        if args.validation_only or args.similarity_weight != 0.01
        else PROTOCOL
    )
    similarity_weight = args.similarity_weight if not is_baseline else 0
    experiment = (
        LIGHTGCN_EXPERIMENT
        if is_lightgcn
        else "001-pemf-cd-reproduction"
        if is_baseline
        else "002-pemf-cd-text-similarity"
    )
    root = repository_root(Path.cwd())
    if not args.worker:
        # A separate owning process enforces the deadline even during a model
        # download, CUDA call, graph construction or final evaluation.
        run_id = args.run_id or secrets.token_hex(4)
        output = root / "research/experiments" / experiment / "artifacts" / run_id
        output.mkdir(parents=True)
        write_json(
            output / "run.json",
            {
                "run_id": run_id,
                "status": "starting",
                "started_at": datetime.now(UTC).isoformat(),
                "run_class": "development",
            },
        )
        command = [
            sys.executable,
            "-m",
            "recsysup.training.ranking_run",
            *argv,
            "--worker",
            "--run-id",
            run_id,
        ]
        print(f"Run {run_id}: {output}", flush=True)
        process_log = (output / "process.log").open("w", encoding="utf-8")
        try:
            child = subprocess.Popen(
                command, cwd=root, stdout=process_log, stderr=subprocess.STDOUT
            )
        except OSError as error:
            process_log.close()
            write_json(
                output / "run.json",
                {
                    "run_id": run_id,
                    "status": "failed",
                    "error": str(error),
                    "exit_code": 1,
                    "run_class": "development",
                },
            )
            raise
        try:
            exit_code = child.wait(timeout=args.max_seconds)
            path = output / "run.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["status"] in {"starting", "running"}:
                record.update(
                    status="failed",
                    exit_code=exit_code,
                    ended_at=datetime.now(UTC).isoformat(),
                    error="worker exited before finalizing; inspect process.log",
                )
                write_json(path, record)
            return exit_code
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            paths = (root / "research/experiments").glob(
                f"*/artifacts/{run_id}/run.json"
            )
            for path in paths:
                record = json.loads(path.read_text(encoding="utf-8"))
                record.update(
                    status="interrupted"
                    if isinstance(error, KeyboardInterrupt)
                    else "timed-out",
                    exit_code=124,
                    ended_at=datetime.now(UTC).isoformat(),
                    error="owning supervisor terminated child at deadline or user interruption",
                )
                write_json(path, record)
            return 124
        finally:
            process_log.close()
    data = root / "data/processed/amazon-instruments-v1-draft"
    raw = root / "data/raw/amazon-2018/Musical_Instruments_5.json.gz"
    manifest = json.loads((data / "manifest.json").read_text())
    for name, digest in manifest["outputs"].items():
        if sha256(data / name) != digest:
            raise ValueError(f"dataset checksum mismatch: {name}")
    artifacts = root / "research/experiments" / experiment / "artifacts"
    previous = [json.loads(p.read_text()) for p in artifacts.glob("*/run.json")]
    attempt = 1 + max(
        (
            r["attempt"]
            for r in previous
            if r.get("variant") == args.variant
            and r.get("protocol_id") == protocol
            and r.get("seed") == args.seed
            and (not is_lightgcn or r.get("n_layers") == args.n_layers)
            and r.get("similarity_weight", 0 if args.variant == "mf" else 0.01)
            == similarity_weight
            and r.get("profile_threshold", 0.0) == args.profile_threshold
            and r.get("validation_only", False) == args.validation_only
            and (not is_shuffled or r.get("shuffle_seed", 0) == args.shuffle_seed)
        ),
        default=0,
    )
    run_id = args.run_id or secrets.token_hex(4)
    output = artifacts / run_id
    output.mkdir(parents=True, exist_ok=args.worker)
    settings_type = LightGCNSettings if is_lightgcn else BPRSettings
    settings = settings_type(
        seed=args.seed,
        train_batch_size=1024,
        device=args.device,
        epochs=args.epochs,
        similarity_weight=similarity_weight,
        **({"n_layers": args.n_layers} if is_lightgcn else {}),
    )
    resolved = {
        **asdict(settings),
        "encoder": ENCODER,
        "encoder_revision": ENCODER_REVISION,
        "encoder_batch_size": args.encoder_batch_size,
        "encoder_device": args.encoder_device,
        "neighbours": 20,
        "profile_threshold": args.profile_threshold,
        "profile_threshold_metric": "raw-cosine-float64",
        "profile_threshold_comparison": ">=",
        "max_seconds": args.max_seconds,
        "pilot": args.pilot,
        "validation_only": args.validation_only,
        "training_engine": "recbole",
        "evaluation_protocol": "recbole-full-sort-v1",
        "tie_policy": "native-torch-topk",
        "checkpoint_selection": "native-recbole-including-equal-validation-scores",
        "profile_source_protocol": SOURCE_PROFILE_PROTOCOL,
    }
    resolved.update(
        experiment_id=experiment,
        variant=args.variant,
        seed=args.seed,
        attempt=attempt,
        dataset_id="amazon-instruments",
        dataset_version="v1-draft",
        split_identity=manifest["outputs"],
        protocol_id=protocol,
        protocol_version="4-recbole-tuning-draft"
        if protocol == TUNING_PROTOCOL
        else "4-recbole-draft",
        run_class="development",
    )
    benchmark = None
    cache_provenance = {}
    cached_neighbours = None
    if is_lightgcn:
        resolved.update(
            model="LightGCN",
            graph_normalization="symmetric-degree-no-self-loops",
            layer_combination="uniform-mean-including-layer-zero",
            l2_representation="initial-id-embeddings",
            l2_reduction="sampled-squared-sum-over-batch-no-half",
            profile_representation="final-propagated-user-embeddings",
            profile_use="neighbour-mean-regularization" if not is_baseline else "none",
        )
    # Both implementations expose the same runtime API; the settings subclass
    # and callable are selected together above.
    benchmark_loader: Callable = (
        load_lightgcn_benchmark if is_lightgcn else load_benchmark
    )
    if args.profile_source_run:
        benchmark = benchmark_loader(data, data.name, settings)
        source_artifacts = (
            root / "research/experiments/002-pemf-cd-text-similarity/artifacts"
            if is_lightgcn
            else artifacts
        )
        profiles, counts, cache_provenance = load_profile_cache(
            source_artifacts,
            args.profile_source_run,
            args.profile_source_sha256,
            user_tokens=benchmark.user_tokens,
            manifest=manifest,
            manifest_sha256=sha256(data / "manifest.json"),
            protocol=SOURCE_PROFILE_PROTOCOL,
            encoder_revision=ENCODER_REVISION,
            recipe_path=root / "src/recsysup/data/text_profiles.py",
        )
        if is_lightgcn:
            cached_neighbours, graph_sha256 = fixed_profile_graph(
                source_artifacts,
                args.profile_source_run,
                profiles,
                args.profile_source_graph_sha256,
            )
            cache_provenance["profile_source_graph_sha256"] = graph_sha256
        if is_shuffled:
            profiles, counts, permutation = shuffle_profiles(
                profiles, counts, seed=args.shuffle_seed
            )
            cache_provenance.update(
                shuffle_seed=args.shuffle_seed,
                source_index_for_target=permutation.tolist(),
                permutation_sha256=hashlib.sha256(
                    permutation.astype("<i8").tobytes()
                ).hexdigest(),
            )
            cached_neighbours = None
        resolved.update(cache_provenance)
    config_hash = hashlib.sha256(
        json.dumps(resolved, sort_keys=True).encode()
    ).hexdigest()
    resolved["config_hash"] = config_hash
    packages = {}
    for package in (
        "torch",
        "recbole",
        "transformers",
        "tokenizers",
        "safetensors",
        "huggingface-hub",
    ):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    record = {
        **cache_provenance,
        "run_id": run_id,
        "run_class": "development",
        "experiment_id": experiment,
        "run_name": (
            f"{experiment[:3]}-{args.variant}"
            + (f"-p{args.shuffle_seed}" if is_shuffled else "")
            + (
                f"-threshold{args.profile_threshold:g}"
                if args.profile_threshold
                else ""
            )
            + f"-lambda{similarity_weight:g}-{protocol}-s{args.seed}-a{attempt}"
        ),
        "variant": args.variant,
        "seed": args.seed,
        **({"n_layers": args.n_layers} if is_lightgcn else {}),
        "attempt": attempt,
        "protocol_id": protocol,
        "similarity_weight": similarity_weight,
        "profile_threshold": args.profile_threshold,
        "validation_only": args.validation_only,
        "training_engine": "recbole",
        "evaluation_protocol": "recbole-full-sort-v1",
        "tie_policy": "native-torch-topk",
        "checkpoint_selection": "native-recbole-including-equal-validation-scores",
        "profile_source_protocol": SOURCE_PROFILE_PROTOCOL,
        "review_status": "pending",
        "config_hash": config_hash,
        "command": [
            sys.executable,
            "-m",
            "recsysup.training.ranking_run",
            *(argv or sys.argv[1:]),
        ],
        "git": git_state(root),
        "environment": {**environment(root), "training_packages": packages},
        "gpu": torch.cuda.get_device_name(0)
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else None,
        "manifest_sha256": sha256(data / "manifest.json"),
        "manifest": manifest,
        "started_at": datetime.now(UTC).isoformat(),
        "process_id": os.getpid(),
        "status": "running",
        "exit_code": None,
    }
    write_json(output / "config.json", resolved)
    write_json(output / "run.json", record)
    snapshot(root, output / "source.zip")
    started = monotonic()
    tracker = None

    def heartbeat(stage, **values):
        if monotonic() - started >= args.max_seconds:
            raise TimeoutError("run wall-time budget exhausted")
        entry = {"time": datetime.now(UTC).isoformat(), "stage": stage, **values}
        print(json.dumps(entry), flush=True)
        with (output / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")

    try:
        import wandb

        tracker = wandb.init(
            project="recsysup",
            group=experiment,
            name=record["run_name"],
            id=run_id,
            job_type="train",
            tags=["dev", "smoke"] if args.pilot else ["dev"],
            dir=str(output),
            mode=args.wandb,
            config={**resolved, "run_class": "development", "protocol_id": protocol},
        )
        tracker.summary["review_status"] = "pending"
        record["wandb"] = {
            "mode": args.wandb,
            "id": tracker.id,
            "url": tracker.url if args.wandb == "online" else None,
        }
        heartbeat("load-data", run_id=run_id, output=str(output))
        if benchmark is None:
            benchmark = benchmark_loader(data, data.name, settings)
        neighbours = None
        if args.variant == "mf-text" and not args.profile_source_run:
            if sha256(raw) != manifest["source"]["sha256"]:
                raise ValueError("raw review checksum mismatch")
            pairs = {
                (str(benchmark.user_tokens[u]), str(benchmark.item_tokens[i]))
                for u, items in benchmark.train.items()
                for i in items
            }
            reviews = training_texts(raw, pairs)
            heartbeat("encode-start", reviews=len(reviews))
            encoder = FrozenEncoder(
                revision=ENCODER_REVISION,
                device=args.encoder_device,
                cache_dir=root / "data/processed/encoder-cache",
            )
            last_log = [0.0]

            def encoding_progress(done, total):
                if monotonic() - last_log[0] > 10 or done == total:
                    heartbeat("encode", done=done, total=total)
                    last_log[0] = monotonic()

            profiles, counts = aggregate_profiles(
                reviews,
                benchmark.user_tokens.tolist(),
                encoder,
                batch_size=args.encoder_batch_size,
                progress=encoding_progress,
            )
            del encoder
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if not is_baseline:
            if is_shuffled:
                np.savez_compressed(
                    output / "permutation.npz", source_index_for_target=permutation
                )
            np.savez_compressed(
                output / "profiles.npz",
                profiles=profiles,
                counts=counts,
                user_tokens=benchmark.user_tokens.astype(str),
            )
            heartbeat("graph-start")
            neighbours = cached_neighbours or cosine_neighbours(profiles)
            original_weights = neighbours[1]
            if args.profile_threshold > 0:
                np.savez_compressed(
                    output / "neighbours-unfiltered.npz",
                    indices=neighbours[0],
                    weights=neighbours[1],
                )
                record["neighbours_unfiltered_sha256"] = sha256(
                    output / "neighbours-unfiltered.npz"
                )
            if args.profile_threshold > 0:
                neighbours = threshold_neighbours(
                    profiles, *neighbours, threshold=args.profile_threshold
                )
            graph_metadata = {
                "profile_threshold": args.profile_threshold,
                "metric": "raw-cosine-float64",
                "comparison": ">=",
                "max_neighbours": 20,
                "candidate_graph": "rebuilt-shuffled-top20"
                if is_shuffled
                else "fixed-source-top20"
                if cached_neighbours
                else "rebuilt-top20",
                "candidate_edges": int(np.count_nonzero(original_weights)),
                "candidate_nonempty_rows": int(
                    np.count_nonzero(original_weights.sum(axis=1))
                ),
                "candidate_profiled_empty_rows": int(
                    np.count_nonzero((counts > 0) & (original_weights.sum(axis=1) == 0))
                ),
                "retained_edges": int(np.count_nonzero(neighbours[1])),
                "nonempty_rows": int(np.count_nonzero(neighbours[1].sum(axis=1))),
                "profiled_empty_rows": int(
                    np.count_nonzero((counts > 0) & (neighbours[1].sum(axis=1) == 0))
                ),
            }
            record["profile_graph"] = graph_metadata
            np.savez_compressed(
                output / "neighbours.npz", indices=neighbours[0], weights=neighbours[1]
            )
            record["neighbours_sha256"] = sha256(output / "neighbours.npz")
            graph_metadata["filtered_sha256"] = record["neighbours_sha256"]
            graph_metadata["unfiltered_sha256"] = record.get(
                "neighbours_unfiltered_sha256", record["neighbours_sha256"]
            )
            write_json(output / "neighbours.json", graph_metadata)
            heartbeat(
                "graph-finished", profiled_users=int(np.count_nonzero(counts > 0))
            )

        def epoch_progress(metrics):
            heartbeat("epoch", **dict(metrics))
            tracker.log(dict(metrics))

        heartbeat("train-start")
        train: Callable = train_lightgcn if is_lightgcn else train_bpr
        result = train(
            data,
            data.name,
            output,
            settings=settings,
            neighbours=neighbours,
            benchmark=benchmark,
            on_epoch=epoch_progress,
            max_seconds=max(0.001, args.max_seconds - (monotonic() - started)),
            evaluate_test=not (args.pilot or args.validation_only),
        )
        tracker.log(result["metrics"])
        write_json(output / "metrics.json", result["metrics"])
        record["status"], record["exit_code"] = "finished", 0
    except BaseException as error:
        (output / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        record.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error=f"{type(error).__name__}: {error}",
            exit_code=1,
        )
        raise
    finally:
        record.update(
            ended_at=datetime.now(UTC).isoformat(),
            elapsed_seconds=monotonic() - started,
        )
        write_json(output / "run.json", record)
        if tracker is not None:
            tracker.finish(exit_code=record["exit_code"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
