"""Write Slurm array scripts for native llama.cpp extraction runs.

`prepare` filters a product catalog JSONL by domain. `sbatch` writes one array job:
each task owns one GPU, starts its own decision server through `product_job`, and runs
the `products` client on one shard (or the `cases` client on a request file). Shard
output directories are stable, so resubmitting the same script resumes finished work.
The script refuses to start if the deployed source or weights differ from what was
recorded when it was written.
"""

import argparse
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]  # .../src
REPO = SRC.parent
SOURCE_FILES = [
    "recsysup/__init__.py",
    *sorted(
        str(p.relative_to(SRC)) for p in (SRC / "recsysup/extraction").glob("*.py")
    ),
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def seconds(limit):
    """Slurm time `[D-]HH:MM:SS` in seconds."""
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d\d):(\d\d)", limit)
    if not match:
        raise ValueError(f"time must be [D-]HH:MM:SS, got {limit!r}")
    days, hours, minutes, secs = (int(x or 0) for x in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + secs


def prepare(args):
    domains = set(args.domains.split(","))
    counts = {d: 0 for d in domains}
    with open(args.catalog, "rb") as source, open(args.out, "wb") as out:
        for line in source:
            domain = json.loads(line)["domain"]
            if domain in domains:
                out.write(line)
                counts[domain] += 1
    missing = [d for d, n in counts.items() if n == 0]
    if missing:
        raise SystemExit(f"no rows for domains {missing}")
    print(
        json.dumps({"out": str(args.out), "rows": counts, "sha256": sha256(args.out)})
    )


def render(args, config):
    runtime = config["runtime"]
    model = config["models"][args.model]
    if args.track == "cases" and args.shards != 1:
        raise ValueError(
            "the cases client has no sharding; split the request file instead"
        )
    if args.track == "products" and not args.schema:
        raise ValueError("products needs --schema")
    budget = seconds(args.time) - 300  # scheduler signal and cleanup margin
    if budget < 900:
        raise ValueError("time limit leaves less than 15 minutes of compute")
    parallel = min(args.shards, runtime["max_parallel_gpus"])
    alias = f"{model['alias']}-{args.run_name}"
    run = f"{args.run_dir}/{args.run_name}"
    checks = "\n".join(f"{sha256(SRC / f)}  {f}" for f in SOURCE_FILES)
    if args.track == "products":
        client = [
            f"--input {args.input}",
            f"--schema {args.schema}",
            f"--shard-index $TASK --shard-count {args.shards}",
            f"--max-row-errors {args.max_row_errors}",
        ]
        if args.features:
            client.append(f"--features {args.features}")
    else:
        client = [f"--requests {args.input}"]
    client += [
        f"--model {alias}",
        f"--model-metadata {model['metadata']}",
        "--output-dir $OUT",
        f"--request-timeout {args.request_timeout}",
    ]
    client_args = " \\\n  ".join(client)
    return f"""#!/bin/bash
#SBATCH --job-name=extract-{args.run_name}
#SBATCH --partition={runtime["partition"]}
#SBATCH --nodelist={runtime["nodelist"]}
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task={runtime["cpus"]}
#SBATCH --mem={model["mem"]}
#SBATCH --time={args.time}
#SBATCH --array=0-{args.shards - 1}%{parallel}
#SBATCH --signal=B:TERM@60
#SBATCH --output={run}/slurm-%A_%a.log
# Written by recsysup.extraction.slurm; model={args.model} track={args.track}
# shards={args.shards} input={args.input}
set -euo pipefail
TASK=${{SLURM_ARRAY_TASK_ID:-0}}
SRC={args.src}
OUT={run}/shard-$(printf %03d "$TASK")
SUPERVISOR=$OUT/attempt-${{SLURM_JOB_ID}}
mkdir -p "$SUPERVISOR"
# Refuse to run with source or weights other than those recorded at generation.
(cd "$SRC" && sha256sum --quiet -c) <<'SHA'
{checks}
SHA
test "$(stat -c %s {model["checkpoint"]})" -eq {model["weights_bytes"]}
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.used,memory.total,utilization.gpu \\
  --format=csv,noheader,nounits -l 30 > "$SUPERVISOR/gpu.csv" &
MONITOR=$!
trap 'kill $MONITOR 2>/dev/null || true' EXIT
export PYTHONPATH="$SRC" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export LD_LIBRARY_PATH={runtime["ld_library_path"]}
{runtime["python"]} -u -m recsysup.extraction.product_job --engine llama-cpp --client-module {args.track} \\
  --server-binary {runtime["server_binary"]} \\
  --checkpoint {model["checkpoint"]} --model-alias {alias} --gpu-layers 99 --threads {runtime["cpus"]} \\
  --port $(({args.base_port or runtime["base_port"]} + TASK)) --max-length {runtime["context"]} --startup-seconds 900 \\
  --max-seconds {budget} --output-dir "$SUPERVISOR" -- \\
  {client_args}
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="filter a product catalog JSONL by domain")
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--domains", required=True, help="comma-separated, e.g. home,books")
    p.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("sbatch", help="write a Slurm array script")
    s.add_argument("--track", choices=("products", "cases"), required=True)
    s.add_argument("--model", required=True, help="key in the models config")
    s.add_argument(
        "--input", required=True, help="cluster path: products JSONL or case requests"
    )
    s.add_argument("--schema", help="cluster path; products only")
    s.add_argument("--features", help="comma-separated question IDs; products only")
    s.add_argument(
        "--src", required=True, help="cluster copy of this repository's src/"
    )
    s.add_argument("--run-dir", required=True, help="cluster directory for runs")
    s.add_argument("--run-name", required=True, help="stable name; reuse it to resume")
    s.add_argument("--shards", type=int, default=2)
    s.add_argument("--time", default="24:00:00")
    s.add_argument(
        "--base-port",
        type=int,
        help="first server port; give concurrent runs on one node disjoint ranges",
    )
    s.add_argument("--max-row-errors", type=int, default=1000)
    s.add_argument("--request-timeout", type=int, default=300)
    s.add_argument(
        "--models-config",
        type=Path,
        default=REPO / "configs/extraction/opus-models.toml",
    )
    s.add_argument("--out", type=Path, required=True, help="local path for the script")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        return prepare(args)
    if args.shards < 1 or not re.fullmatch(r"[A-Za-z0-9._-]+", args.run_name):
        parser.error("shards must be positive and run name must be [A-Za-z0-9._-]")
    config = tomllib.loads(args.models_config.read_text())
    if args.model not in config["models"]:
        parser.error(f"unknown model {args.model}; known: {sorted(config['models'])}")
    try:
        script = render(args, config)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.write_text(script)
    print(
        f"wrote {args.out}; copy src/ to {args.src} and run: sbatch {args.out.name}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
