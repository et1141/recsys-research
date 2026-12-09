"""Command-line interface of the project.

recsysup exp plan|run|status|select <spec> [options]
recsysup train --method mf --dataset <name> [--param key=value ...]   (exploration)
recsysup run-cell <spec> --key <run_key>     (used by every executor)
recsysup prepare-split <dataset>
recsysup export-features <dataset> --store ... --recipe ... --features ... --name ...
recsysup graph-overlap <dataset> --profiles a b ...   (neighbour-set agreement)
"""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

WANDB = ("disabled", "offline", "online")
EXECUTORS = ("local", "slurm", "queue", "modal")


def add_execution(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--executor", choices=EXECUTORS, default="local")
    parser.add_argument(
        "--wandb", choices=WANDB, default="online", help="online: W&B is the done index"
    )
    parser.add_argument("--dry-run", action="store_true", help="print or render only")
    parser.add_argument("--parallel", type=int, default=2, help="Slurm array limit")
    parser.add_argument("--partition", default="student-nvidia")
    parser.add_argument(
        "--time", default="08:00:00", help="Slurm time per task, [D-]HH:MM:SS"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recsysup", description=__doc__.split("\n")[0]
    )
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    exp = commands.add_parser("exp", help="plan, run, inspect and select an experiment")
    exp.add_argument("action", choices=("plan", "run", "status", "select"))
    exp.add_argument("spec", type=Path, help="research/experiments/<id>/spec.toml")
    exp.add_argument("--stage", type=int, choices=(1, 2), default=1)
    add_execution(exp)
    exp.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="keep cells with variant|method|profile|seed|params.<name>=value (repeatable)",
    )
    exp.add_argument(
        "--smoke", action="store_true", help="1 epoch, job type smoke, never done"
    )
    exp.add_argument(
        "--include-running",
        action="store_true",
        help="dispatch runs whose record says running again (stale records)",
    )
    exp.add_argument(
        "--allow-code-change",
        action="store_true",
        help="stage 2: run although the code differs from stage 1 (warns)",
    )

    train = commands.add_parser(
        "train", help="one exploratory stage-1 run without a spec (VALID only)"
    )
    train.add_argument("--method", required=True)
    train.add_argument("--dataset", required=True)
    train.add_argument("--profile", help="name in configs/profiles.toml")
    train.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="model parameter; value is a TOML literal (repeatable)",
    )
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--experiment", default="explore", help="W&B group label")
    train.add_argument("--max-seconds", type=float)
    train.add_argument(
        "--save-topk", action="store_true", help="write <split>-topk.jsonl per user"
    )
    train.add_argument("--remote", action="store_true", help=argparse.SUPPRESS)
    add_execution(train)

    cell = commands.add_parser("run-cell", help="train and evaluate one run key")
    cell.add_argument("spec", type=Path)
    cell.add_argument("--key", required=True)
    cell.add_argument("--wandb", choices=WANDB, default="online")
    cell.add_argument("--executor", choices=EXECUTORS, default="local")
    cell.add_argument("--smoke", action="store_true")
    cell.add_argument("--max-seconds", type=float)
    cell.add_argument(
        "--save-topk", action="store_true", help="write <split>-topk.jsonl per user"
    )

    split = commands.add_parser("prepare-split", help="write a registered split")
    split.add_argument("dataset")
    split.add_argument("--seed", type=int, default=0)

    features = commands.add_parser("export-features", help="export a feature table")
    features.add_argument("dataset")
    features.add_argument("--store", type=Path, required=True, help="extraction SQLite")
    features.add_argument("--recipe", required=True)
    features.add_argument(
        "--features", required=True, help="comma-separated ids and group:<name>"
    )
    features.add_argument("--name", required=True, help="table name")

    overlap = commands.add_parser(
        "graph-overlap", help="neighbour-set agreement of profile graphs (no training)"
    )
    overlap.add_argument("dataset")
    overlap.add_argument(
        "--profiles", nargs="+", required=True, help="names in configs/profiles.toml"
    )
    overlap.add_argument("--stage", type=int, choices=(1, 2), default=1)
    overlap.add_argument("--seed", type=int, default=0, help="shuffle seed")
    overlap.add_argument("--out", type=Path, help="also write the JSON here")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.command is None:
        parser.print_help()
        return 0
    from recsysup.spec import SpecError

    try:
        if args.command == "exp":
            return experiment(args)
        if args.command == "run-cell":
            return run_cell(args)
        if args.command == "train":
            return train(args)
        if args.command == "prepare-split":
            from recsysup.datasets import prepare_leave_last_two

            print(
                json.dumps(
                    prepare_leave_last_two(args.dataset, seed=args.seed), indent=2
                )
            )
            return 0
        if args.command == "graph-overlap":
            return graph_overlap(args)
        return export_features(args)
    except (SpecError, FileExistsError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def experiment(args) -> int:

    from recsysup import launch, run
    from recsysup.spec import SpecError, filter_cells, load_spec

    if args.smoke and args.stage != 1:
        raise SpecError("--smoke is stage 1 only: smoke runs never evaluate TEST")
    spec = load_spec(args.spec)
    try:
        records = run.records(spec.experiment, args.wandb)
    except Exception as error:  # network, login or project errors
        raise SpecError(
            f"cannot read W&B runs ({error}); log in, or use --wandb disabled "
            "for local records"
        ) from error
    if args.action == "select":
        selection = launch.select(spec, records)
        print(json.dumps(selection["variants"], indent=2))
        for name, variant in selection["variants"].items():
            if len(variant["git_commits"]) > 1:
                print(f"WARNING: {name} mixes commits {variant['git_commits']}")
            if variant["truncated_runs"]:
                print(
                    f"WARNING: {name} has {variant['truncated_runs']} truncated runs "
                    "(epoch budget ran out before early stopping)"
                )
        path = spec.selection_path
        if path.is_relative_to(run.ROOT):
            path = path.relative_to(run.ROOT)
        print(f"commit {path} before stage 2")
        return 0
    cells = filter_cells(spec.stage_cells(args.stage), args.only)
    if args.action in ("plan", "status"):
        rows = launch.status(cells, records)
        for cell, state in rows:
            if args.action == "plan":
                profile = cell.profile_name
                print(
                    f"{cell.variant}\t{cell.cell_id[:6]}\ts{cell.seed}\t{state}\t"
                    f"profile={profile}\t{json.dumps(cell.params, sort_keys=True)}"
                )
        counts: dict[str, int] = {}
        for _, state in rows:
            counts[state] = counts.get(state, 0) + 1
        print(
            f"stage {args.stage}: {len(rows)} runs, {len({c.cell_id for c in cells})} "
            f"cells: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        )
        if args.stage == 2:
            selection = spec.selection() or {}
            for problem in launch.stage2_problems(selection, records, cells, None):
                print(f"WARNING: {problem}")
        return 0
    skip = run.done_keys(records)
    running = {
        c.run_key
        for c in cells
        if records.get(c.run_key, {}).get("status") == "running"
    }
    if running and not args.include_running and not args.smoke:
        print(
            f"{len(running)} runs are running; not dispatched again "
            "(--include-running to override). Queued jobs that have not started "
            "have no record: check the queue before a second exp run"
        )
        skip |= running
    pending = args.smoke or any(c.run_key not in skip for c in cells)
    if pending and not args.dry_run and not args.smoke:
        # Results must be traceable to a commit; run-cell checks it per run.
        os.environ["RECSYSUP_COMMIT"] = head = launch.require_clean()
        if args.stage == 2 and (
            problems := launch.stage2_problems(
                spec.selection() or {}, records, cells, head
            )
        ):
            message = "stage 2 must run the stage-1 code:\n  " + "\n  ".join(problems)
            if not args.allow_code_change:
                raise SpecError(message + "\n(--allow-code-change to run anyway)")
            print(f"WARNING: {message}", file=sys.stderr)
    if pending and args.executor != "modal" and not args.dry_run:
        from recsysup.datasets import load_split

        load_split(spec.dataset)  # fail once here, not in every run (Modal: volume)
    keys = launch.launch(
        spec,
        cells,
        args.executor,
        wandb_mode=args.wandb,
        done=skip,
        smoke=args.smoke,
        dry_run=args.dry_run,
        runs_root=run.runs_root(),
        slurm=slurm_options(args),
    )
    print(f"{len(keys)} pending of {len(cells)} runs")
    return 0


def slurm_options(args) -> dict:
    return {"parallel": args.parallel, "partition": args.partition, "time": args.time}


def train(args) -> int:
    from recsysup import launch, run
    from recsysup.spec import SpecError, explore_cell, literal

    params = {}
    for item in args.param:
        key, sep, text = item.partition("=")
        if not sep or not key:
            raise SpecError(f"--param needs key=value, got {item!r}")
        params[key] = literal(text)
    cell = explore_cell(
        args.method, args.dataset, params, args.profile, args.seed, args.experiment
    )
    print(f"{cell.name} run_key={cell.run_key}")
    if args.executor == "local" or args.remote:
        if not args.dry_run:
            record = run.run_cell(
                cell,
                runs_root=run.runs_root(),
                wandb_mode=args.wandb,
                executor=args.executor,
                max_seconds=args.max_seconds,
                save_topk=args.save_topk,
            )
            print(json.dumps(record["summary"], indent=2))
        return 0
    task = ["train", "--method", args.method, "--dataset", args.dataset]
    task += ["--profile", args.profile] if args.profile else []
    task += [f"--param={item}" for item in args.param]
    task += ["--seed", str(args.seed), "--experiment", args.experiment]
    task += ["--max-seconds", str(args.max_seconds)] if args.max_seconds else []
    task += ["--save-topk"] if args.save_topk else []
    task += ["--wandb", args.wandb, "--executor", args.executor, "--remote"]
    launch.dispatch(
        [task],
        args.executor,
        label=args.experiment,
        wandb_mode=args.wandb,
        dry_run=args.dry_run,
        runs_root=run.runs_root(),
        slurm=slurm_options(args),
    )
    return 0


def run_cell(args) -> int:
    from dataclasses import replace

    from recsysup import run
    from recsysup.spec import SpecError, load_spec

    spec = load_spec(args.spec)
    cell = spec.find(args.key)
    if args.smoke and cell.stage != 1:
        raise SpecError("--smoke is stage 1 only: smoke runs never evaluate TEST")
    if args.smoke:
        cell = replace(cell, job_type="smoke")
    elif cell.run_key in run.done_keys(run.records(spec.experiment, args.wandb)):
        print(f"{cell.run_key} is already done")
        return 0
    if cell.stage == 2 and not os.environ.get("RECSYSUP_COMMIT"):
        from recsysup import launch

        # By hand: pin the clean HEAD and check the code, as exp run does.
        head = launch.require_clean()
        selection = spec.selection() or {}
        if problems := launch.stage2_problems(selection, {}, [cell], head):
            raise SpecError(
                "stage 2 must run the stage-1 code:\n  " + "\n  ".join(problems)
            )
        os.environ["RECSYSUP_COMMIT"] = head
    record = run.run_cell(
        cell,
        runs_root=run.runs_root(),
        wandb_mode=args.wandb,
        executor=args.executor,
        max_seconds=args.max_seconds,
        save_topk=args.save_topk,
    )
    print(json.dumps(record["summary"], indent=2))
    return 0


def export_features(args) -> int:
    from recsysup.datasets import data_root
    from recsysup.profiles import export_feature_table
    from recsysup.profiles.spec import expand_features
    from recsysup.spec import dataset_entry

    entry = dataset_entry(args.dataset)
    ids = expand_features("--features", args.features.split(","))
    out = data_root() / entry.directory / "features" / f"{args.name}.npz"
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(export_feature_table(args.store, entry, args.recipe, ids, out))
    return 0


def graph_overlap(args) -> int:
    """Build each profile graph on one stage and compare every pair."""
    import torch

    from recsysup.datasets import load_split
    from recsysup.profiles import build_graph
    from recsysup.profiles.graph import neighbour_overlap
    from recsysup.run import encoder_device, runs_root
    from recsysup.spec import dataset_entry, resolve_profile

    entry = dataset_entry(args.dataset)
    split = load_split(args.dataset)
    if split.manifest_sha256 != entry.manifest_sha256:
        raise ValueError("the prepared split differs from the registered manifest")
    stage = split.stage(args.stage)
    graphs = {}
    for name in args.profiles:
        graphs[name] = build_graph(
            resolve_profile(name),
            stage,
            entry,
            seed=args.seed,
            cache_dir=runs_root() / "cache",
            device=encoder_device(torch),
        )
        print(f"built {name}", file=sys.stderr)
    result = {
        "dataset": args.dataset,
        "stage": args.stage,
        "seed": args.seed,
        "graphs": {
            n: {**g.info["stats"], "graph_hash": g.info["graph_hash"]}
            for n, g in graphs.items()
        },
        "pairs": [
            {"a": a, "b": b, **neighbour_overlap(graphs[a], graphs[b])}
            for i, a in enumerate(args.profiles)
            for b in args.profiles[i + 1 :]
        ],
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
