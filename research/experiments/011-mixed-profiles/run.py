"""One isolated RecBole training/evaluation invocation per process."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import traceback
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch


def model_class():
    from recsysup.models.profile import PairwiseProfileBPR

    class ProfileBPR(PairwiseProfileBPR):
        """Keep the class name used by this experiment's archived checkpoints."""

    return ProfileBPR


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(source):
    return {str(p.relative_to(source)): sha256(p) for p in sorted(source.rglob("*.py"))}


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def finite(value):
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v) for v in value)
    return not isinstance(value, (float, np.floating)) or bool(np.isfinite(value))


def local_environment(output):
    os.environ["WANDB_MODE"] = "disabled"
    for name, subdir in [
        ("WANDB_DIR", "wandb"),
        ("XDG_CACHE_HOME", "cache"),
        ("MPLCONFIGDIR", "matplotlib"),
        ("TORCH_HOME", "torch"),
    ]:
        location = output / subdir
        location.mkdir()
        os.environ[name] = str(location)
    os.chdir(output)


def effective_device(requested, environment):
    """RecBole gpu_id is a visibility mask, not a post-mask logical device ID."""
    if not requested.startswith("cuda") or not environment.get("SLURM_JOB_ID"):
        return requested, None
    if requested not in ("cuda", "cuda:0"):
        raise ValueError("single-GPU Slurm runs must request logical cuda:0")
    mask = environment.get("CUDA_VISIBLE_DEVICES", "")
    if not mask or mask == "-1" or "," in mask or ":" in mask:
        raise ValueError("expected one Slurm-assigned CUDA visibility token")
    # Maintained load_benchmark passes the suffix as RecBole's gpu_id. RecBole
    # then sets CUDA_VISIBLE_DEVICES to that token and uses logical torch cuda:0.
    return "cuda:" + mask, mask


def setup(args):
    runtime_device, assigned_mask = effective_device(args.device, os.environ)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable; refusing CPU fallback"
        )
    source = args.source.resolve()
    if not (source / "recsysup" / "training" / "ranking.py").is_file():
        raise ValueError("--source must be the immutable package src directory")
    sys.path.insert(0, str(source))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    local_environment(output)
    from recsysup.training.ranking import BPRSettings, load_benchmark, seed_everything

    settings = BPRSettings(
        seed=args.seed,
        l2=args.l2,
        similarity_weight=args.profile_lambda,
        epochs=args.epochs,
        device=runtime_device,
        train_batch_size=args.batch_size,
    )
    benchmark = load_benchmark(args.data.resolve(), args.dataset, settings)
    if (
        assigned_mask is not None
        and os.environ.get("CUDA_VISIBLE_DEVICES") != assigned_mask
    ):
        raise RuntimeError("RecBole changed the Slurm-assigned GPU visibility mask")
    from recsysup.data.mixed_profiles import align_graph

    seed_everything(args.seed)
    model = model_class()(benchmark.config, benchmark.train_loader.dataset).to(
        benchmark.config["device"]
    )
    if args.graph:
        with np.load(args.graph, allow_pickle=False) as graph:
            model.set_neighbours(*align_graph(graph, benchmark.user_tokens))
    elif args.profile_lambda:
        raise ValueError("nonzero lambda requires --graph")
    packages = {}
    for name in ("torch", "numpy", "recbole", "scipy", "pandas", "scikit-learn"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    code_dir = Path(__file__).resolve().parent
    manifest = {
        "started_utc": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "mode": args.command,
        "settings": asdict(settings),
        "source": str(source),
        "source_sha256": source_hashes(source),
        "runner_sha256": {p.name: sha256(p) for p in sorted(code_dir.glob("*.py"))},
        "input_sha256": {
            str(p): sha256(p)
            for p in [
                args.data / f"{args.dataset}.{split}.inter"
                for split in ("train", "valid", "test")
            ]
            + ([args.graph] if args.graph else [])
        },
        "packages": packages,
        "python": sys.version,
        "torch_cuda": torch.version.cuda,
        "device": str(benchmark.config["device"]),
        "cuda_device_name": torch.cuda.get_device_name(benchmark.config["device"])
        if str(benchmark.config["device"]).startswith("cuda")
        else None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "slurm_assigned_cuda_mask": assigned_mask,
        "max_seconds": 600 if args.pilot else 2000,
        "wandb_mode": "disabled",
        "pilot": args.pilot,
        "evaluate_test_during_selection": False,
        "penalty": "lambda * unique-batch-user-mean(sum_v(w_uv * sum_d((U_ud-U_vd)^2)))",
        "config": str(benchmark.config),
    }
    write_json(output / "manifest.json", manifest)
    freeze = sorted(
        {
            f"{dist.metadata['Name']}=={dist.version}"
            for dist in importlib.metadata.distributions()
        }
    )
    (output / "package-versions.txt").write_text("\n".join(freeze) + "\n")
    return output, benchmark, model, manifest


def train(args, output, benchmark, model):
    from recsysup.training.engine import fit_model, load_checkpoint

    before = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    result = fit_model(
        benchmark,
        model,
        output,
        max_seconds=600 if args.pilot else 2000,
        evaluate_test=False,
    )
    if not finite(result) or not all(
        torch.isfinite(p).all() for p in model.parameters()
    ):
        raise FloatingPointError("nonfinite result or learned parameters")
    deltas = {
        n: float((p.detach().cpu() - before[n]).abs().max())
        for n, p in model.named_parameters()
    }
    if not deltas or not all(v > 0 for v in deltas.values()):
        raise AssertionError("training did not update every trainable parameter tensor")
    # Restore into a new instance and compare every parameter and graph buffer.
    restored = model_class()(benchmark.config, benchmark.train_loader.dataset).to(
        benchmark.config["device"]
    )
    load_checkpoint(output / "best.pt", restored, benchmark)
    restored_exact = all(
        torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items()
    )
    if not restored_exact:
        raise AssertionError("checkpoint restore differs from selected model")
    write_json(
        output / "verification.json",
        {
            "parameter_max_abs_updates": deltas,
            "checkpoint_restore_exact": restored_exact,
            "all_parameters_finite": True,
            "pilot": args.pilot,
            "checkpoint_sha256": sha256(output / "best.pt"),
            "test_evaluated": False,
        },
    )
    return result


def evaluate_selected(args, output, benchmark, model):
    from recsysup.training.engine import evaluate, load_checkpoint

    checkpoint = args.checkpoint.resolve()
    # Root freezes selection before this entrypoint is used. A matching hash is
    # mandatory; the caller cannot accidentally evaluate an unselected checkpoint.
    selection = json.loads(args.selection.read_text())
    checkpoint_hash = sha256(checkpoint)

    def contains_hash(value):
        if isinstance(value, dict):
            return any(contains_hash(v) for v in value.values())
        if isinstance(value, list):
            return any(contains_hash(v) for v in value)
        return value == checkpoint_hash

    if not contains_hash(selection):
        raise ValueError("checkpoint SHA256 is absent from frozen selection")
    load_checkpoint(checkpoint, model, benchmark)
    result = evaluate(
        model, benchmark, split="test", output_path=output / "test-topk.jsonl"
    )
    if not finite(result):
        raise FloatingPointError("nonfinite test metrics")
    write_json(
        output / "test.json",
        {
            "metrics": result,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_hash,
            "selection_sha256": sha256(args.selection),
        },
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate"):
        child = subparsers.add_parser(command)
        child.add_argument("--source", type=Path, required=True)
        child.add_argument("--data", type=Path, required=True)
        child.add_argument("--dataset", required=True)
        child.add_argument("--output", type=Path, required=True)
        child.add_argument("--graph", type=Path)
        child.add_argument("--l2", type=float, required=True)
        child.add_argument("--lambda", dest="profile_lambda", type=float, default=0)
        child.add_argument("--seed", type=int, default=11)
        child.add_argument("--epochs", type=int, default=300)
        child.add_argument("--batch-size", type=int, default=1024)
        child.add_argument("--device", default="cuda:0")
        child.add_argument("--pilot", action="store_true")
        if command == "evaluate":
            child.add_argument("--checkpoint", type=Path, required=True)
            child.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args()
    if args.pilot and (
        args.command != "train" or args.epochs > 2 or args.profile_lambda <= 0
    ):
        parser.error("--pilot requires train, epochs <= 2, and lambda > 0")
    # Resolve every path before changing into the run-local working directory.
    for name in ("source", "data", "output", "graph", "checkpoint", "selection"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, value.resolve())
    output = args.output
    try:
        output, benchmark, model, _manifest = setup(args)
        result = (
            train(args, output, benchmark, model)
            if args.command == "train"
            else evaluate_selected(args, output, benchmark, model)
        )
        write_json(
            output / "completion.json",
            {
                "status": "completed",
                "result": result,
                "finished_utc": datetime.now(UTC).isoformat(),
            },
        )
    except Exception:
        # Never alter an existing attempt when exclusive directory creation fails.
        if output.exists() and Path.cwd() == output:
            (output / "failure.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
