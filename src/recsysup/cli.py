"""Command-line interface of the project.

recsysup exp plan|run|status|select <spec> [options]
recsysup train --method mf --dataset <name> [--param key=value ...]   (exploration)
recsysup run-cell <spec> --key <run_key>     (used by every executor)
recsysup prepare-split <dataset>
recsysup export-features <dataset> --store ... --recipe ... --features ... --name ...
recsysup features list|status|dry-run|random|init-dataset|ingest|rebuild-catalog [options]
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
    parser.add_argument(
        "--parallel", type=int, default=2, help="GPUs at once (Slurm, Modal)"
    )
    parser.add_argument("--partition", default="student-nvidia")
    parser.add_argument(
        "--time",
        default="08:00:00",
        help="time limit per run (Slurm, Modal), [D-]HH:MM:SS",
    )
    parser.add_argument("--gpu", default="T4", help="Modal GPU type, such as T4 or A10")
    parser.add_argument(
        "--per-gpu", type=int, default=1, help="runs that share one Modal GPU"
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

    fstore = commands.add_parser(
        "features", help="query and manage the Parquet + DuckDB feature store"
    )
    fstore.add_argument("--root", type=Path, default=Path("data/features"))
    fsub = fstore.add_subparsers(dest="action", required=True)

    f_list = fsub.add_parser("list", help="list registered feature variants")
    f_list.add_argument("--dataset")
    f_list.add_argument("--feature")
    f_list.add_argument("--recipe")

    f_status = fsub.add_parser("status", help="show coverage or one review's features")
    f_status.add_argument("--dataset", required=True)
    f_status.add_argument("--before", type=int)
    f_status.add_argument("--after", type=int)
    f_status.add_argument("--review", dest="review_id")

    f_dry = fsub.add_parser("dry-run", help="estimate missing reviews, windows, shards")
    f_dry.add_argument("--dataset", required=True)
    f_dry.add_argument("--before", type=int)
    f_dry.add_argument("--after", type=int)
    f_dry.add_argument("--variant")
    f_dry.add_argument("--recipe")
    f_dry.add_argument("--feature")
    f_dry.add_argument("--new", action="store_true")
    f_dry.add_argument("--shard-size", type=int, default=48)
    f_dry.add_argument("--max-words", type=int, default=1500)

    f_rand = fsub.add_parser(
        "random", help="show a random review with all or one feature"
    )
    f_rand.add_argument("--dataset")
    f_rand.add_argument(
        "--name", help="feature_id or variant_name (omit to show all features)"
    )
    f_rand.add_argument("--recipe", help="filter by recipe_name")
    f_rand.add_argument("--before", type=int)
    f_rand.add_argument("--after", type=int)
    f_rand.add_argument(
        "--known", action="store_true", help="skip reviews where top_label == 'unknown'"
    )
    f_rand.add_argument("--seed", type=int)

    f_init = fsub.add_parser("init-dataset", help="build <dataset>/reviews.parquet")
    f_init.add_argument("--dataset", required=True)
    f_init.add_argument("--raw", type=Path, required=True)
    f_init.add_argument("--description", default="")
    f_init.add_argument("--skip-raw-sha", action="store_true")

    f_ing = fsub.add_parser("ingest", help="ingest a completed extraction out/ dir")
    f_ing.add_argument("--dataset", required=True)
    f_ing.add_argument("--run-id", required=True)
    f_ing.add_argument("--out-dir", type=Path, required=True)
    f_ing.add_argument("--features-json", type=Path, required=True)
    f_ing.add_argument("--state-file", type=Path, required=True)
    f_ing.add_argument("--model-metadata", type=Path)
    f_ing.add_argument("--model-weights-sha256")
    f_ing.add_argument("--runtime-version")
    f_ing.add_argument("--model-name")
    f_ing.add_argument("--recipe-name")
    f_ing.add_argument("--recipe-description", default="")
    f_ing.add_argument("--shard-suffix", default="-movies")
    f_ing.add_argument("--backend", default="jev-systemone")
    f_ing.add_argument("--max-words", type=int, default=1500)
    f_ing.add_argument("--notes", default="")

    fsub.add_parser("rebuild-catalog", help="rebuild catalog.duckdb from Parquets")

    f_exp = fsub.add_parser(
        "export-npz", help="export selected variants for a split to FORMAT=1 .npz"
    )
    f_exp.add_argument("--dataset", required=True)
    f_exp.add_argument("--split-dir", type=Path, required=True)
    f_exp.add_argument("--out", type=Path, required=True)
    f_exp.add_argument("--recipes", help="comma-separated recipe_names")
    f_exp.add_argument(
        "--variants", help="comma-separated variant_names or variant_ids"
    )

    emb = commands.add_parser(
        "embeddings", help="compute and manage centralized review embeddings"
    )
    esub = emb.add_subparsers(dest="action", required=True)
    e_comp = esub.add_parser(
        "compute", help="embed all non-blank reviews for a dataset"
    )
    e_comp.add_argument("--dataset", required=True)
    e_comp.add_argument("--model", default="all-MiniLM-L6-v2")
    e_comp.add_argument("--batch-size", type=int, default=512)
    e_comp.add_argument("--device", default="cuda")
    e_comp.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    e_comp.add_argument("--overwrite", action="store_true")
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
        if args.command == "features":
            return features_store(args)
        if args.command == "embeddings":
            from recsysup.embeddings import compute_embeddings

            print(
                json.dumps(
                    compute_embeddings(
                        args.dataset,
                        args.model,
                        device=args.device,
                        batch_size=args.batch_size,
                        dtype=args.dtype,
                        overwrite=args.overwrite,
                    ),
                    indent=2,
                )
            )
            return 0
        return export_features(args)
    except (SpecError, FileExistsError, FileNotFoundError, ValueError) as error:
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
        gpu=args.gpu,
        per_gpu=args.per_gpu,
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
        gpu=args.gpu,
        per_gpu=args.per_gpu,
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


def features_store(args) -> int:
    from recsysup import features as fstore

    if args.action == "list":
        print(
            fstore.format_list(
                args.root,
                dataset=args.dataset,
                feature=args.feature,
                recipe=args.recipe,
            )
        )
    elif args.action == "status":
        print(
            fstore.format_status(
                args.root,
                dataset=args.dataset,
                before=args.before,
                after=args.after,
                review_id=args.review_id,
            )
        )
    elif args.action == "dry-run":
        print(
            fstore.format_dry_run(
                args.root,
                dataset=args.dataset,
                before=args.before,
                after=args.after,
                variant=args.variant,
                recipe=args.recipe,
                feature=args.feature,
                new=args.new,
                shard_size=args.shard_size,
                max_words=args.max_words,
            )
        )
    elif args.action == "random":
        print(
            fstore.format_random(
                args.root,
                dataset=args.dataset,
                name=args.name,
                recipe=args.recipe,
                before=args.before,
                after=args.after,
                known=args.known,
                seed=args.seed,
            )
        )
    elif args.action == "init-dataset":
        print(
            json.dumps(
                fstore.init_dataset(
                    root=args.root,
                    dataset_id=args.dataset,
                    raw_path=args.raw,
                    description=args.description,
                    skip_raw_sha=args.skip_raw_sha,
                ),
                indent=2,
            )
        )
    elif args.action == "ingest":
        print(
            json.dumps(
                fstore.ingest_run(
                    root=args.root,
                    dataset_id=args.dataset,
                    run_id=args.run_id,
                    out_dir=args.out_dir,
                    features_json=args.features_json,
                    state_file=args.state_file,
                    model_metadata=args.model_metadata,
                    model_weights_sha256=args.model_weights_sha256,
                    runtime_version=args.runtime_version,
                    model_name=args.model_name,
                    recipe_name=args.recipe_name,
                    recipe_description=args.recipe_description,
                    shard_suffix=args.shard_suffix,
                    backend=args.backend,
                    max_words=args.max_words,
                    notes=args.notes,
                ),
                indent=2,
            )
        )
    elif args.action == "rebuild-catalog":
        print(fstore.rebuild_catalog(args.root))
    elif args.action == "export-npz":
        print(
            json.dumps(
                fstore.export_npz(
                    root=args.root,
                    dataset=args.dataset,
                    split_dir=args.split_dir,
                    out=args.out,
                    recipes=[x.strip() for x in args.recipes.split(",") if x.strip()]
                    if args.recipes
                    else None,
                    variants=[x.strip() for x in args.variants.split(",") if x.strip()]
                    if args.variants
                    else None,
                ),
                indent=2,
            )
        )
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


if __name__ == "__main__":
    raise SystemExit(main())
