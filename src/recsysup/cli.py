"""Command-line interface of the project."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from recsysup.data import amazon_magazine
from recsysup.tracking.provenance import ProvenanceError, git_state, repository_root
from recsysup.training.config import ConfigError, load_config
from recsysup.training.run import OFFICIAL_UNAVAILABLE, RunError, execute_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recsysup", description="RECSYSUP research commands."
    )
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    train = commands.add_parser(
        "train-config",
        help="run training and evaluation from a TOML configuration",
        description=(
            "Run training and evaluation from a TOML configuration. Outputs go "
            "to research/experiments/<experiment_id>/artifacts/<run_id>/."
        ),
    )
    train.add_argument("config", type=Path, help="path to the TOML configuration")
    train.add_argument(
        "--mode",
        choices=["development", "official"],
        default="development",
        help="run class (default: development; official is not available yet)",
    )
    train.add_argument(
        "--wandb",
        choices=["disabled", "offline", "online"],
        default="disabled",
        help="W&B mode for this invocation (default: disabled)",
    )
    train.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="experiments directory (default: <repository>/research/experiments)",
    )

    prepare = commands.add_parser(
        "prepare-amazon-magazine",
        help="prepare Amazon Magazine Subscriptions for protocol amazon-magazine-v1",
        description=(
            "Deduplicate, 5-core filter and split the raw reviews file. Writes "
            "RecBole benchmark files and manifest.json to a new directory."
        ),
    )
    prepare.add_argument("raw", type=Path, help="Magazine_Subscriptions.json.gz")
    prepare.add_argument("out_dir", type=Path, help="output directory (must not exist)")
    instruments = commands.add_parser(
        "prepare-amazon-instruments",
        help="prepare official Musical Instruments 5-core for amazon-instruments-v1",
    )
    instruments.add_argument("raw", type=Path, help="Musical_Instruments_5.json.gz")
    instruments.add_argument(
        "out_dir", type=Path, help="output directory (must not exist)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "train-config":
        return _train_config(args, ["recsysup", *argv])
    if args.command in {"prepare-amazon-magazine", "prepare-amazon-instruments"}:
        return _prepare_amazon_magazine(args)
    parser.error(f"unknown command {args.command!r}")


def _train_config(args: argparse.Namespace, command: list[str]) -> int:
    try:
        if args.mode == "official":
            raise RunError(OFFICIAL_UNAVAILABLE)
        root = repository_root(Path.cwd())
        config = load_config(args.config)
        experiments_dir = args.output_root or root / "research" / "experiments"
        run_dir = execute_run(
            config,
            root=root,
            experiments_dir=experiments_dir,
            mode=args.mode,
            wandb_mode=args.wandb,
            command=command,
        )
    except (ConfigError, ProvenanceError, RunError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"run finished: {run_dir}")
    print((run_dir / "metrics.json").read_text(encoding="utf-8"), end="")
    return 0


def _prepare_amazon_magazine(args: argparse.Namespace) -> int:
    try:
        root = repository_root(Path.cwd())
        metadata: dict[str, Any] = (
            {
                "dataset": "Amazon Review Data (2018), Musical Instruments, official 5-core",
                "protocol_id": "amazon-instruments-v1",
            }
            if args.command == "prepare-amazon-instruments"
            else {}
        )
        manifest = amazon_magazine.prepare(
            args.raw, args.out_dir, code_version=git_state(root), **metadata
        )
    except (FileExistsError, ProvenanceError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(manifest["filter_steps"], indent=2))
    print(json.dumps(manifest["splits"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
