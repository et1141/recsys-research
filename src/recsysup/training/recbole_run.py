"""Run native RecBole models with the project's run identity and outputs.

The YAML file contains RecBole configuration, not a second training framework.
Use ``python -m recsysup.training.recbole_run --help`` for the entry point.
"""

import argparse
import hashlib
import json
import logging
import sys
from collections.abc import Sequence
from contextlib import chdir
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

from recsysup.recbole_compat import apply_numpy2_compat
from recsysup.training.config import RunConfig


def resolve_model(name: str) -> type:
    """Resolve scientific extensions explicitly, otherwise use RecBole."""
    apply_numpy2_compat()
    from recbole.utils import get_model

    if name == "global-mean":
        raise ValueError(
            "global-mean used the retired CSV training path. Select a RecBole "
            "model and provide RecBole atomic data files instead."
        )
    if name == "LightGCN":
        from recsysup.models.lightgcn import LightGCN

        return LightGCN
    if name in {"ProfileBPR", "ProfileLightGCN"}:
        from recsysup.models import profile

        return getattr(profile, name)
    return get_model(name)


def train_recbole(config: RunConfig, root: Path, run_dir: Path) -> dict[str, float]:
    """Delegate loading, sampling, fitting, stopping and metrics to RecBole."""
    apply_numpy2_compat()
    import recbole
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils import init_seed

    data_dir = (root / config.dataset_path).resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)
    splits = config.model.params.get("benchmark_filename")
    required = (
        [data_dir / f"{data_dir.name}.{split}.inter" for split in splits]
        if splits
        else [data_dir / f"{data_dir.name}.inter"]
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    model_class = resolve_model(config.model.name)
    parameters = {
        **config.model.params,
        "data_path": str(data_dir.parent),
        "seed": config.seed,
        "checkpoint_dir": str(run_dir.resolve()),
        "save_dataset": False,
        "save_dataloaders": False,
        # Tracking is managed once by execute_run, with an explicit mode.
        "log_wandb": False,
    }
    # RecBole 1.2 derives its device from gpu_id even with use_gpu=False.
    # An empty GPU ID is its native CPU selection.
    if parameters.get("use_gpu") is False:
        parameters["gpu_id"] = ""
    base_name = {
        "ProfileBPR": "BPR",
        "ProfileLightGCN": "LightGCN",
    }.get(config.model.name)
    # Native defaults follow class names, so load the parent's YAML explicitly
    # for research subclasses that inherit a native baseline architecture.
    base_files = (
        [str(Path(recbole.__file__).parent / "properties/model" / f"{base_name}.yaml")]
        if base_name
        else None
    )
    native = Config(
        model=model_class,
        dataset=data_dir.name,
        config_file_list=base_files,
        config_dict=parameters,
    )
    _evaluate_test(native)
    init_seed(native["seed"], native["reproducibility"])
    dataset = create_dataset(native)
    train_data, valid_data, test_data = cast(
        tuple[Any, Any, Any], data_preparation(native, dataset)
    )
    model = model_class(native, train_data.dataset).to(native["device"])
    if base_name and float(native["similarity_weight"] or 0):
        _load_neighbours(model, native, root, dataset, run_dir)
    _write_json(run_dir / "recbole-config.json", native.final_config_dict)
    _write_json(
        run_dir / "data-identity.json",
        {
            str(path.relative_to(data_dir)): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(data_dir.iterdir())
            if path.is_file()
            and path.suffix in {".inter", ".user", ".item", ".kg", ".link", ".net"}
        },
    )
    _write_json(
        run_dir / "training-environment.json",
        {name: version(name) for name in ("recbole", "torch", "numpy", "scipy")},
    )
    return _fit(native, model, train_data, valid_data, test_data, run_dir)


def _load_neighbours(model, native, root: Path, dataset, run_dir: Path) -> None:
    import numpy as np

    graph_file = native["profile_neighbours"]
    if not isinstance(graph_file, str):
        raise TypeError(
            "profile_neighbours must name an NPZ file with indices, weights and "
            "user_tokens when similarity_weight is nonzero"
        )
    graph_path = (root / graph_file).resolve()
    with np.load(graph_path, allow_pickle=False) as graph:
        expected = dataset.field2id_token[native["USER_ID_FIELD"]].astype(str)
        if "user_tokens" not in graph or not np.array_equal(
            graph["user_tokens"].astype(str), expected
        ):
            raise ValueError(
                "profile neighbour user_tokens differ from RecBole mapping"
            )
        metadata = None
        if "indptr" in graph:
            from recsysup.data.profile_neighbours import validate_csr, validate_metadata

            if "metadata" not in graph:
                raise ValueError("compact graph requires metadata")
            metadata = json.loads(str(graph["metadata"].item()))
            arrays = validate_csr(
                graph["indptr"], graph["indices"], graph["weights"], len(expected)
            )
            validate_metadata(metadata, arrays)
            model.set_neighbours_csr(*arrays)
        else:
            model.set_neighbours(graph["indices"], graph["weights"])
    _write_json(
        run_dir / "profile-identity.json",
        {
            "path": str(graph_path),
            "metadata": metadata,
            "sha256": hashlib.sha256(graph_path.read_bytes()).hexdigest(),
        },
    )


def _fit(native, model, train_data, valid_data, test_data, run_dir):
    """Call the native trainer, including model-specific trainers.

    RecBole 1.2 writes TensorBoard files relative to CWD. This entry point runs
    in one process; resolve paths first and keep that scoped output run-local.
    """
    import torch
    from recbole.utils import get_trainer

    run_dir = run_dir.resolve()
    with chdir(run_dir):
        trainer = get_trainer(native["MODEL_TYPE"], native["model"])(native, model)
        trainer.saved_model_file = str(run_dir / "best.pt")
        try:
            _, valid = trainer.fit(
                train_data, valid_data, saved=True, show_progress=False
            )
            valid_metrics = {
                f"valid/{key}": float(value) for key, value in (valid or {}).items()
            }
            if not _evaluate_test(native):
                return valid_metrics
            # This is the checkpoint just written by this process. RecBole 1.2
            # checkpoints contain Config objects, requiring explicit trust on
            # PyTorch >=2.6. Never use this for an untrusted downloaded pickle.
            checkpoint = torch.load(
                trainer.saved_model_file,
                map_location=native["device"],
                weights_only=False,
            )
            model.load_state_dict(checkpoint["state_dict"])
            model.load_other_parameter(checkpoint.get("other_parameter"))
            test = trainer.evaluate(
                test_data, load_best_model=False, show_progress=False
            )
            return {
                **valid_metrics,
                **{f"test/{key}": float(value) for key, value in test.items()},
            }
        finally:
            trainer.tensorboard.close()


def _evaluate_test(native) -> bool:
    """Allow validation-only screens; historical runs evaluate test by default."""
    value = native["evaluate_test"]
    if value is not None and not isinstance(value, bool):
        raise ValueError("evaluate_test must be a boolean")
    return value is not False


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    import yaml

    from recsysup.tracking.provenance import repository_root
    from recsysup.training.config import ModelConfig, parse_config
    from recsysup.training.run import execute_run

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="RecBole model or profile extension"
    )
    parser.add_argument("--config", required=True, type=Path, help="RecBole YAML file")
    parser.add_argument("--experiment", required=True, help="Experiment folder slug")
    parser.add_argument("--variant", required=True, help="Variant slug")
    parser.add_argument("--protocol", required=True, help="Evaluation protocol ID")
    parser.add_argument("--protocol-version", required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--output", type=Path, help="Experiments root directory")
    parser.add_argument(
        "--wandb", choices=("disabled", "offline", "online"), default="disabled"
    )
    args = parser.parse_args(argv)
    parameters = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(parameters, dict):
        parser.error("--config must contain a YAML mapping")
    dataset = parameters.pop("dataset", None)
    data_path = parameters.pop("data_path", None)
    if not isinstance(dataset, str) or not isinstance(data_path, str):
        parser.error("the YAML file must define dataset and data_path")
    declared_model = parameters.pop("model", args.model)
    if declared_model != args.model:
        parser.error("YAML model differs from --model")
    root = repository_root(Path.cwd())
    data_dir = (root / data_path / dataset).resolve()
    if not data_dir.is_relative_to(root):
        parser.error("dataset must be within the repository")
    config = parse_config(
        {
            "experiment_id": args.experiment,
            "variant": args.variant,
            "seed": parameters.pop("seed", 0),
            "dataset_id": dataset,
            "dataset_version": args.dataset_version,
            "dataset_path": data_dir.relative_to(root).as_posix(),
            "protocol_id": args.protocol,
            "protocol_version": args.protocol_version,
            "model": vars(ModelConfig(args.model, parameters)),
        }
    )
    run_dir = execute_run(
        config,
        root=root,
        experiments_dir=args.output or root / "research/experiments",
        mode="development",
        wandb_mode=args.wandb,
        command=[
            sys.executable,
            "-m",
            "recsysup.training.recbole_run",
            *(sys.argv[1:] if argv is None else argv),
        ],
    )
    print(f"run finished: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
