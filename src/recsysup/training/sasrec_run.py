"""One bounded exp007 development run with archived training configuration."""

import argparse
import hashlib
import json
import os
import secrets
import shutil
import sys
import traceback
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from recsysup.data.amazon_magazine import sha256
from recsysup.data.profile_cache import shuffle_profiles
from recsysup.data.sequential import PROTOCOL, prepare_sequential
from recsysup.data.text_profiles import (
    ENCODER,
    FrozenEncoder,
    aggregate_profiles,
    cosine_neighbours,
    training_texts,
)
from recsysup.training.ranking import validate_neighbours
from recsysup.training.sasrec import VARIANTS, SASRecSettings, train_sasrec

EXPERIMENT = "007-sasrec-profile"
RAW_SHA256 = "e3ae8a3f0d70bf63242a49539a8847d30216a3aa2938c049c7f43d0473fef1bc"
ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def configuration_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def source_profiles(artifacts, benchmark, recipe_sha):
    """Only a completed real-profile run with identical inputs can supply control data."""
    candidates = []
    for path in artifacts.glob("*/run.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record.get("variant") == "sasrec-profile"
            and record.get("status") == "finished"
            and not record.get("pilot")
            and record.get("manifest_sha256") == benchmark.manifest_sha256
            and record.get("profile_recipe_sha256") == recipe_sha
            and record.get("encoder") == ENCODER
            and record.get("encoder_revision") == ENCODER_REVISION
        ):
            candidates.append((record["ended_at"], path.parent, record))
    if not candidates:
        raise ValueError("shuffled run requires a completed matching real-profile run")
    _, directory, record = max(candidates, key=lambda x: x[0])
    profile_path = directory / "profiles.npz"
    if sha256(profile_path) != record["profiles_sha256"]:
        raise ValueError("source profile checksum differs")
    with np.load(profile_path, allow_pickle=False) as data:
        if not np.array_equal(data["user_tokens"], benchmark.user_tokens):
            raise ValueError("source profile user mapping differs")
        profiles, counts = data["profiles"].copy(), data["counts"].copy()
    if (
        profiles.shape != (len(benchmark.user_tokens), 384)
        or counts.shape != (len(profiles),)
        or not np.isfinite(profiles).all()
        or (counts < 0).any()
        or counts[0] != 0
        or np.any(profiles[counts == 0] != 0)
        or not np.allclose(np.linalg.norm(profiles[counts > 0], axis=1), 1, atol=1e-5)
    ):
        raise ValueError("invalid source profile values")
    return profiles, counts, record


def upload_configuration(tracker, output, run_id):
    """Upload actual files in addition to SDK config fields."""
    import wandb

    artifact = wandb.Artifact(f"007-training-config-{run_id}", type="training-config")
    for name in ("config.json", "dataset-manifest.json", "source-manifest.json"):
        path = output / name
        if path.exists():
            tracker.save(str(path), base_path=str(output), policy="now")
            artifact.add_file(str(path), name=name)
    tracker.log_artifact(artifact)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--max-seconds", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--wandb", choices=("disabled", "online"), default="disabled")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--raw-path", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.max_seconds <= 1800 or args.seed < 0:
        parser.error("invalid time limit or seed")
    if args.pilot and (args.epochs != 1 or args.wandb != "disabled"):
        parser.error("pilot requires one epoch and disabled tracking")
    archive = Path(os.environ.get("RECSYSUP_SOURCE_ARCHIVE", ""))
    if not archive.is_file() or sha256(archive) != args.source_sha256:
        parser.error("a verified development source archive is required")
    root = Path(__file__).resolve().parents[3]
    artifacts = root / "research/experiments" / EXPERIMENT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    run_id = secrets.token_hex(4)
    output = artifacts / run_id
    output.mkdir()
    existing = []
    for path in artifacts.glob("*/run.json"):
        previous = json.loads(path.read_text(encoding="utf-8"))
        if (
            previous.get("variant") == args.variant
            and previous.get("seed") == args.seed
        ):
            existing.append(previous.get("attempt", 0))
    attempt = max(existing, default=0) + 1
    started = monotonic()
    record = {
        "run_id": run_id,
        "variant": args.variant,
        "seed": args.seed,
        "attempt": attempt,
        "pilot": args.pilot,
        "run_class": "development",
        "review_status": "pending",
        "source_sha256": args.source_sha256,
        "source_commit": os.environ.get("RECSYSUP_SOURCE_COMMIT"),
        "command": [
            sys.executable,
            "-m",
            "recsysup.training.sasrec_run",
            *(argv or sys.argv[1:]),
        ],
        "started_at": datetime.now(UTC).isoformat(),
        "status": "running",
        "exit_code": None,
    }
    write_json(output / "run.json", record)
    shutil.copyfile(archive, output / "source.zip")
    shutil.copyfile(root / "source-manifest.json", output / "source-manifest.json")
    tracker = None

    def heartbeat(stage, **values):
        if monotonic() - started >= args.max_seconds:
            raise TimeoutError("exp007 invocation time limit reached")
        entry = {"time": datetime.now(UTC).isoformat(), "stage": stage, **values}
        print(json.dumps(entry), flush=True)
        with (output / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")

    try:
        heartbeat("data-start", run_id=run_id)
        if sha256(args.raw_path) != RAW_SHA256:
            raise ValueError("raw Musical Instruments checksum differs")
        benchmark = prepare_sequential(
            args.raw_path, root / "data/processed" / PROTOCOL
        )
        write_json(output / "dataset-manifest.json", benchmark.manifest)
        record["manifest_sha256"] = benchmark.manifest_sha256
        heartbeat(
            "data-ready",
            users=len(benchmark.train),
            items=len(benchmark.item_tokens) - 1,
        )
        profile_variant = args.variant in ("sasrec-profile", "sasrec-profile-shuffled")
        settings = SASRecSettings(
            seed=args.seed,
            device=args.device,
            epochs=args.epochs,
            similarity_weight=0.01 if profile_variant else 0.0,
        )
        recipe_sha = sha256(root / "src/recsysup/data/text_profiles.py")
        neighbours = None
        profile_provenance = {}
        if profile_variant:
            if args.variant.endswith("-shuffled"):
                profiles, counts, source = source_profiles(
                    artifacts, benchmark, recipe_sha
                )
                profiles, counts, permutation = shuffle_profiles(
                    profiles, counts, seed=0
                )
                np.savez_compressed(
                    output / "permutation.npz", source_index_for_target=permutation
                )
                profile_provenance.update(
                    profile_source_run=source["run_id"],
                    profile_source_sha256=source["profiles_sha256"],
                    shuffle_seed=0,
                )
            else:
                pairs = {
                    (str(benchmark.user_tokens[u]), str(benchmark.item_tokens[i]))
                    for u, items in benchmark.train.items()
                    for i in items
                }
                reviews = training_texts(args.raw_path, pairs)
                heartbeat("encode-start", reviews=len(reviews))
                encoder = FrozenEncoder(
                    revision=ENCODER_REVISION,
                    device=args.device,
                    cache_dir=root / "data/processed/encoder-cache",
                )
                last_log = [0.0]

                def progress(done, total):
                    if monotonic() - last_log[0] >= 10 or done == total:
                        heartbeat("encode", done=done, total=total)
                        last_log[0] = monotonic()

                profiles, counts = aggregate_profiles(
                    reviews,
                    benchmark.user_tokens.tolist(),
                    encoder,
                    batch_size=64,
                    progress=progress,
                )
                del encoder
                if args.device == "cuda":
                    torch.cuda.empty_cache()
            np.savez_compressed(
                output / "profiles.npz",
                profiles=profiles,
                counts=counts,
                user_tokens=benchmark.user_tokens,
            )
            heartbeat("graph-start")
            neighbours = cosine_neighbours(profiles)
            validate_neighbours(*neighbours, len(benchmark.user_tokens))
            np.savez_compressed(
                output / "neighbours.npz", indices=neighbours[0], weights=neighbours[1]
            )
            profile_provenance.update(
                profiles_sha256=sha256(output / "profiles.npz"),
                neighbours_sha256=sha256(output / "neighbours.npz"),
                profile_recipe_sha256=recipe_sha,
                encoder=ENCODER,
                encoder_revision=ENCODER_REVISION,
            )
            record.update(profile_provenance)
            heartbeat("graph-ready", profiled_users=int((counts > 0).sum()))
        config = {
            "experiment_id": EXPERIMENT,
            "variant": args.variant,
            "seed": args.seed,
            "attempt": attempt,
            "dataset_id": "amazon-musical-instruments-2018",
            "dataset_version": "sequential-recbole-v2",
            "protocol_id": PROTOCOL,
            "protocol_version": 2,
            "split_identity": benchmark.manifest["outputs"],
            "manifest_sha256": benchmark.manifest_sha256,
            "run_class": "development",
            "pilot": args.pilot,
            "source_sha256": args.source_sha256,
            "training": asdict(settings),
            "objective": "recbole-bpr-on-all-chronological-prefixes",
            "backbone": "recbole-native-sasrec",
            "legacy_results_comparable": False,
            "optimizer": {"name": "Adam", "betas": [0.9, 0.999], "weight_decay": 0},
            "neighbours": 20 if profile_variant else 0,
            "selection_metric": "valid/ndcg@10",
            "tuning": "none",
            "max_seconds": args.max_seconds,
            **profile_provenance,
        }
        config["config_hash"] = configuration_hash(config)
        record["config_hash"] = config["config_hash"]
        write_json(output / "config.json", config)
        write_json(output / "run.json", record)
        import wandb

        tracker = wandb.init(
            project="recsysup",
            group=EXPERIMENT,
            name=f"007-{args.variant}-s{args.seed}-a{attempt}",
            id=run_id,
            job_type="train",
            tags=["dev", "smoke"] if args.pilot else ["dev"],
            dir=str(output),
            mode=args.wandb,
            config=config,
        )
        tracker.summary["review_status"] = "pending"
        record["wandb"] = {
            "mode": args.wandb,
            "id": tracker.id,
            "url": tracker.url if args.wandb == "online" else None,
        }
        if args.wandb == "online":
            upload_configuration(tracker, output, run_id)
        write_json(
            output / "environment.json",
            {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda": getattr(getattr(torch, "version", None), "cuda", None),
                "device": torch.cuda.get_device_name(0)
                if args.device == "cuda"
                else "cpu",
                "numpy": np.__version__,
                "wandb": wandb.__version__,
            },
        )

        def on_epoch(metrics):
            heartbeat("epoch", **dict(metrics))
            tracker.log(dict(metrics))

        heartbeat("train-start")
        result = train_sasrec(
            benchmark,
            output,
            settings=settings,
            variant=args.variant,
            neighbours=neighbours,
            on_epoch=on_epoch,
            max_seconds=max(0.001, args.max_seconds - (monotonic() - started)),
            evaluate_test=not args.pilot,
        )
        tracker.log(result["metrics"])
        tracker.summary.update(result["metrics"])
        tracker.summary["best_epoch"] = result["best_epoch"]
        write_json(output / "metrics.json", result["metrics"])
        record.update(status="finished", exit_code=0, best_epoch=result["best_epoch"])
    except BaseException as error:
        (output / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        record.update(
            status="failed", exit_code=1, error=f"{type(error).__name__}: {error}"
        )
        raise
    finally:
        record.update(
            ended_at=datetime.now(UTC).isoformat(),
            elapsed_seconds=monotonic() - started,
        )
        write_json(output / "run.json", record)
        if tracker is not None:
            tracker.save(str(output / "run.json"), base_path=str(output), policy="now")
            tracker.finish(exit_code=record["exit_code"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
