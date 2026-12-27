"""Unified, resumable cluster feature extraction orchestrator.

Stages (each independently resumable) under ``<extract_root>/<run_id>/``:
  1. prepare  -- compute missing reviews from the feature store, write shards,
                 freeze code/schema/model metadata, render Slurm + fleet scripts.
  2. launch   -- run smoke pilot once, then submit Slurm and/or JEV-fleet jobs.
  3. watch    -- monitor progress, enforce disk guard, skip permanently failed
                 shards, and relaunch stopped workers up to --max-restarts.
  4. ingest   -- validate and ingest ``out/`` into the Parquet feature store.

``run`` chains all stages end-to-end as a single idempotent command on ``cymes``.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from typing import Any

from recsysup import features as fstore

from . import schema

DEFAULT_EXTRACT_ROOT = Path(
    os.environ.get("RECSYSUP_EXTRACT_ROOT", "/Ziob/333490/recsys-runs/extractions")
)
DEFAULT_QUEUE_BIN = os.environ.get(
    "RECSYSUP_QUEUE_BIN", "/Ziob/333490/queue/.venv-cymes/bin/q"
)
DEFAULT_SLURM_SERVER = (
    "/Ziob/333490/decision-bench/runtimes/llama/llama-b12676/llama-server"
)
DEFAULT_SLURM_LD_LIBRARY_PATH = (
    "/Ziob/333490/decision-bench/runtimes/llama/llama-b12676:"
    "/Ziob/333490/decision-bench/runtimes/llama/cudart-llama-b12676-bin-ubuntu-cuda-12.8-x64"
)
DEFAULT_SLURM_MODEL_DIR = "/Ziob/333490/decision-bench/models"
DEFAULT_LAB_SERVER = (
    "/ziob/333490/jev-fleet/runtimes/llama-b12676-cuda12.2-sm86/llama-server"
)
DEFAULT_MODEL_METADATA: dict[str, Any] = {
    "repo": "ggml-org/Clef-Flash-GGUF",
    "file": "Clef-Flash-Q4_K_M.gguf",
    "model_name": "clef-flash-q4km",
    "weights_sha256": "eef2968c238a80d49d340430f22410ea3db9934ad1c6fdb233a503cbf9a9b54e",
    "quantization": "Q4_K_M",
    "llama_cpp_build": "b12676",
    "context": 8192,
    "physical_batch": 8192,
    "parallel": 1,
    "cache_prompt": False,
}

DISK_GUARD_BYTES = 5 * 2**30  # 5 GiB
DEFAULT_SHARD_SIZE = 48
DEFAULT_LONG_WORDS = 750
DEFAULT_MAX_WORDS = 1500
DEFAULT_MAX_FAILURES = 3
SMOKE_REVIEWS = 10

ALL_DEFAULT_COMPUTE = ("3060", "opus0", "opus2", "opus3")
KNOWN_SLURM_NODES = frozenset({"opus0", "opus1", "opus2", "opus3"})
RUN_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
EXTRACTION_CODE_FILES = (
    "__init__.py",
    "runner.py",
    "schema.py",
    "store.py",
    "worker.py",
)


def default_store_root() -> Path:
    env = os.environ.get("RECSYSUP_FEATURES_ROOT")
    if env:
        return Path(env)
    cluster_root = Path("/Ziob/333490/recsys-data/features")
    if cluster_root.exists():
        return cluster_root
    return fstore.DEFAULT_STORE_ROOT


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _to_lab_path(path: str | Path) -> str:
    return str(path).replace("/Ziob/", "/ziob/")


def resolve_run_dir(run_ref: str | Path, extract_root: Path | None = None) -> Path:
    """Resolve either a run_id under extract_root or a direct directory path."""
    p = Path(run_ref)
    if (p / "run.json").is_file() or p.is_absolute() or len(p.parts) > 1:
        return p
    root = extract_root if extract_root is not None else DEFAULT_EXTRACT_ROOT
    return root / str(run_ref)


def load_run_manifest(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "run.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def parse_compute(spec: str | list[str]) -> list[str]:
    """Parse --compute into canonical ordered pool list.

    ``all`` expands to ``3060,opus0,opus2,opus3`` (excluding faulty ``opus1``).
    Explicitly passing ``opus1`` is allowed with a stderr warning.
    """
    raw_items = spec.split(",") if isinstance(spec, str) else spec
    tokens: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            tok = part.strip().lower()
            if tok:
                tokens.append(tok)
    if not tokens:
        raise ValueError("Empty --compute specification.")
    result: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        expanded = list(ALL_DEFAULT_COMPUTE) if tok == "all" else [tok]
        for entry in expanded:
            if entry != "3060" and entry not in KNOWN_SLURM_NODES:
                raise ValueError(
                    f"Unknown compute target {entry!r}. Allowed: all, 3060, "
                    + ", ".join(sorted(KNOWN_SLURM_NODES))
                )
            if entry == "opus1" and entry not in seen:
                print(
                    "WARNING: opus1 has known faulty GPUs and is excluded from 'all'; "
                    "proceeding because it was requested explicitly.",
                    file=sys.stderr,
                )
            if entry not in seen:
                seen.add(entry)
                result.append(entry)
    return result


def _load_model_metadata(model_metadata_path: Path | None) -> dict[str, Any]:
    if model_metadata_path is not None:
        data = json.loads(model_metadata_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(
                f"Model metadata must be a JSON object: {model_metadata_path}"
            )
        return data
    return dict(DEFAULT_MODEL_METADATA)


def _freeze_extraction_code(run_dir: Path) -> Path:
    src_pkg = Path(__file__).resolve().parent
    dst_root = run_dir / "code" / "src" / "recsysup"
    dst_ext = dst_root / "extraction"
    dst_ext.mkdir(parents=True, exist_ok=True)
    init_file = dst_root / "__init__.py"
    if not init_file.exists():
        init_file.write_text("", encoding="utf-8")
    for name in EXTRACTION_CODE_FILES:
        shutil.copyfile(src_pkg / name, dst_ext / name)
    return run_dir / "code" / "src"


def _fleet_worker_cmd(
    *,
    run_dir: Path,
    shards_dir: Path,
    dataset_id: str,
    model_id: str,
    model_file: str,
    model_sha256: str,
    max_words: int,
    limit_sec: int,
    smoke_only: bool,
) -> str:
    run_lab = _to_lab_path(run_dir)
    shards_lab = _to_lab_path(shards_dir)
    extra = " --smoke-only" if smoke_only else ""
    body = f"""set -euo pipefail
export PYTHONPATH={shlex.quote(run_lab)}/code/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
export LLAMA_CTX=8192
export FULL_WORKER="$(hostname -s)-$$"
run_dir={shlex.quote(run_lab)}
shards_dir={shlex.quote(shards_lab)}
[[ $(df -B1 --output=avail "$run_dir" | tail -1) -gt {DISK_GUARD_BYTES} ]]
[[ $(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]]
model={shlex.quote(model_file)}
m=""
for cand in /tmp/i333490/jev/$model /var/tmp/i333490-022-full/$model /var/tmp/i333490-exp025/$model /ziob/333490/decision-bench/models/$model; do
  if [[ -f "$cand" ]]; then m="$cand"; break; fi
done
[[ -n "$m" ]] || {{ echo "model file $model not found" >&2; exit 1; }}
echo "{model_sha256}  $m" | sha256sum -c
server={shlex.quote(DEFAULT_LAB_SERVER)}
[[ -x "$server" ]] || {{ echo "server binary not found: $server" >&2; exit 1; }}
t=$(mktemp -d /var/tmp/jev.XXXXXXXX)
trap 'rc=$?; mkdir -p "$run_dir/logs"; cp "$t/server.log" "$run_dir/logs/$FULL_WORKER-server.log" 2>/dev/null || true; if (( rc == 0 )); then rm -rf "$t"; else echo "retained $t" >&2; fi' EXIT
timeout -k 30 {limit_sec} "$HOME/.local/bin/python3.12" -m recsysup.extraction.worker \
  --shards-dir "$shards_dir" \
  --run-dir "$run_dir" \
  --local-dir "$t" \
  --server "$server" \
  --model "$m" \
  --dataset {shlex.quote(dataset_id)} \
  --model-id {shlex.quote(model_id)} \
  --words {max_words}{extra}"""
    outer = limit_sec + 600
    return f"timeout -k 30 {outer} bash -c {shlex.quote(body)}"


def _render_slurm_3090(
    *,
    run_id: str,
    run_dir: Path,
    shards_dir: Path,
    dataset_id: str,
    model_id: str,
    model_file: str,
    model_sha256: str,
    max_words: int,
    slurm_hours: int,
    total_shards: int,
    smoke_only: bool = False,
) -> str:
    limit_sec = 1800 if smoke_only else max(600, slurm_hours * 3600 - 300)
    time_str = "00:30:00" if smoke_only else f"{slurm_hours:02d}:00:00"
    job_name = f"{run_id}-pilot" if smoke_only else f"{run_id}-3090"
    extra = " --smoke-only" if smoke_only else ""
    ref_check = (
        ""
        if smoke_only
        else 'test -s "$run_dir/smoke/reference/answers.jsonl.gz" || { echo "missing smoke reference"; exit 1; }\n'
    )
    return f"""#!/usr/bin/env bash
#SBATCH --job-name={job_name}
#SBATCH --partition=student-nvidia
#SBATCH --gres=gpu:{"1" if smoke_only else "2"}
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --nodes=1
#SBATCH --time={time_str}
#SBATCH --nice=1000
#SBATCH --signal=B:TERM@120
#SBATCH --output={run_dir}/logs/slurm-%j.out
set -uo pipefail
export TZ=Europe/Warsaw
run_dir={shlex.quote(str(run_dir))}
shards_dir={shlex.quote(str(shards_dir))}
cd "$run_dir" || exit 1
mkdir -p logs
[[ ! -e $run_dir/STOP ]] || exit 0
[[ $(df -B1 --output=avail "$run_dir" | tail -1) -gt {DISK_GUARD_BYTES} ]] || {{ echo "disk guard"; exit 0; }}
[[ $(ls -1 "$run_dir/out" 2>/dev/null | wc -l) -lt {total_shards} ]] || exit 0
{ref_check}gpus=${{CUDA_VISIBLE_DEVICES:-}}; [[ -n $gpus ]] || {{ echo "no allocated GPU"; exit 1; }}
model={shlex.quote(f"{DEFAULT_SLURM_MODEL_DIR}/{model_file}")}
echo "{model_sha256}  $model" | sha256sum -c || exit 1
server={shlex.quote(DEFAULT_SLURM_SERVER)}
export LD_LIBRARY_PATH={shlex.quote(DEFAULT_SLURM_LD_LIBRARY_PATH)}
export PYTHONPATH=$run_dir/code/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
host=$(hostname -s)
pids=()
trap 'kill -TERM "${{pids[@]}}" 2>/dev/null; wait; exit 143' TERM
i=0
for g in ${{gpus//,/ }}; do
  [[ $(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]] || {{ echo "GPU $g busy"; continue; }}
  t=$(mktemp -d /tmp/jev.XXXXXXXX)
  ( export CUDA_VISIBLE_DEVICES=$g LLAMA_CTX=8192 SLURM_ARRAY_TASK_ID=$((72 + i)) FULL_WORKER="$host-g$g-3090-${{SLURM_JOB_ID}}"
    timeout -k 30 {limit_sec} /usr/bin/python3.12 -m recsysup.extraction.worker \
      --shards-dir "$shards_dir" \
      --run-dir "$run_dir" \
      --local-dir "$t" \
      --server "$server" \
      --model "$model" \
      --dataset {shlex.quote(dataset_id)} \
      --model-id {shlex.quote(model_id)} \
      --words {max_words}{extra} > "logs/${{SLURM_JOB_ID}}-g$g.log" 2>&1
    rc=$?; echo "worker g$g exit $rc"; cp "$t/server.log" "logs/${{SLURM_JOB_ID}}-g$g-server.log" 2>/dev/null || true; rm -rf "$t"; exit $rc ) &
  pids+=($!)
  i=$((i + 1))
done
wait
echo "done $(date -Is) out=$(ls -1 "$run_dir/out" 2>/dev/null | wc -l)"
"""


def _render_slurm_3080(
    *,
    run_id: str,
    run_dir: Path,
    shards_dir: Path,
    dataset_id: str,
    model_id: str,
    model_file: str,
    model_sha256: str,
    max_words: int,
    slurm_hours: int,
    total_shards: int,
    smoke_only: bool = False,
) -> str:
    limit_sec = 1800 if smoke_only else max(600, slurm_hours * 3600 - 300)
    time_str = "00:30:00" if smoke_only else f"{slurm_hours:02d}:00:00"
    job_name = f"{run_id}-pilot" if smoke_only else f"{run_id}-3080"
    extra = " --smoke-only" if smoke_only else ""
    ref_check = (
        ""
        if smoke_only
        else 'test -s "$run_dir/smoke/reference/answers.jsonl.gz" || { echo "missing smoke reference"; exit 1; }\n'
    )
    return f"""#!/usr/bin/env bash
#SBATCH --job-name={job_name}
#SBATCH --partition=student-nvidia
#SBATCH --gres=gpu:{"1" if smoke_only else "2"}
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --nodes=1
#SBATCH --time={time_str}
#SBATCH --nice=1000
#SBATCH --signal=B:TERM@120
#SBATCH --output={run_dir}/logs/slurm-%j.out
set -uo pipefail
export TZ=Europe/Warsaw
run_dir={shlex.quote(str(run_dir))}
shards_dir={shlex.quote(str(shards_dir))}
cd "$run_dir" || exit 1
mkdir -p logs
[[ ! -e $run_dir/STOP ]] || exit 0
[[ $(df -B1 --output=avail "$run_dir" | tail -1) -gt {DISK_GUARD_BYTES} ]] || {{ echo "disk guard"; exit 0; }}
[[ $(ls -1 "$run_dir/out" 2>/dev/null | wc -l) -lt {total_shards} ]] || exit 0
{ref_check}gpus=${{CUDA_VISIBLE_DEVICES:-}}; [[ -n $gpus ]] || {{ echo "no allocated GPU"; exit 1; }}
model={shlex.quote(f"{DEFAULT_SLURM_MODEL_DIR}/{model_file}")}
echo "{model_sha256}  $model" | sha256sum -c || exit 1
server={shlex.quote(DEFAULT_SLURM_SERVER)}
export LD_LIBRARY_PATH={shlex.quote(DEFAULT_SLURM_LD_LIBRARY_PATH)}
export PYTHONPATH=$run_dir/code/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
host=$(hostname -s)
g0=${{gpus%%,*}}
ctx=
for c in 8192 6144 4096; do
  log=logs/${{SLURM_JOB_ID}}-ctxtest-$c.log
  CUDA_VISIBLE_DEVICES=$g0 "$server" -m "$model" --host 127.0.0.1 --port 19990 -ngl 999 --fit off -c $c -b $c -ub $c -np 1 -t 4 --no-cache-prompt > "$log" 2>&1 &
  sp=$!
  okc=0
  for _ in $(seq 90); do
    kill -0 $sp 2>/dev/null || break
    curl -s http://127.0.0.1:19990/health | grep -q '"ok"' && {{ okc=1; break; }}
    sleep 2
  done
  used=$(nvidia-smi -i "$g0" --query-gpu=memory.used --format=csv,noheader,nounits)
  kill $sp 2>/dev/null; wait $sp 2>/dev/null; sleep 3
  echo "ctx test $c: started=$okc memory.used=${{used}}MiB"
  if (( okc )) && (( used < 9216 )); then ctx=$c; break; fi
done
[[ -n $ctx ]] || {{ echo "no context fits"; exit 1; }}
echo "chosen ctx $ctx"
pids=()
trap 'kill -TERM "${{pids[@]}}" 2>/dev/null; wait; exit 143' TERM
i=0
for g in ${{gpus//,/ }}; do
  [[ $(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]] || {{ echo "GPU $g busy"; continue; }}
  t=$(mktemp -d /tmp/jev.XXXXXXXX)
  ( export CUDA_VISIBLE_DEVICES=$g LLAMA_CTX=$ctx SLURM_ARRAY_TASK_ID=$((82 + i)) FULL_WORKER="$host-g$g-3080c$ctx-${{SLURM_JOB_ID}}"
    timeout -k 30 {limit_sec} /usr/bin/python3.12 -m recsysup.extraction.worker \
      --shards-dir "$shards_dir" \
      --run-dir "$run_dir" \
      --local-dir "$t" \
      --server "$server" \
      --model "$model" \
      --dataset {shlex.quote(dataset_id)} \
      --model-id {shlex.quote(model_id)} \
      --words {max_words}{extra} > "logs/${{SLURM_JOB_ID}}-g$g.log" 2>&1
    rc=$?; echo "worker g$g exit $rc"; cp "$t/server.log" "logs/${{SLURM_JOB_ID}}-g$g-server.log" 2>/dev/null || true; rm -rf "$t"; exit $rc ) &
  pids+=($!)
  i=$((i + 1))
done
wait
echo "done $(date -Is) out=$(ls -1 "$run_dir/out" 2>/dev/null | wc -l)"
"""


def _scan_missing_reviews(
    raw_path: Path,
    *,
    expected_sha256: str,
    skip_raw_sha: bool,
    done_ids: set[str],
    before: int | None,
    after: int | None,
    long_words: int,
) -> tuple[list[tuple[str, str, str, str, float, int, bool]], dict[str, int]]:
    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw review file not found: {raw_path}")
    if expected_sha256 and not skip_raw_sha:
        actual = _file_sha256(raw_path)
        if actual != expected_sha256:
            raise ValueError(
                f"Raw file SHA-256 mismatch for {raw_path}: {actual} != {expected_sha256}"
            )
    opener = gzip.open if raw_path.suffix == ".gz" else open
    records: list[tuple[str, str, str, str, float, int, bool]] = []
    stats: dict[str, int] = {
        "total": 0,
        "blank_skipped": 0,
        "date_skipped": 0,
        "already_done": 0,
        "missing": 0,
        "missing_long": 0,
    }
    with opener(raw_path, "rt", encoding="utf-8") as fh:
        for index, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            stats["total"] += 1
            ts = int(row.get("unixReviewTime", row.get("timestamp", 0)))
            year = datetime.fromtimestamp(ts, UTC).year
            if before is not None and year >= before:
                stats["date_skipped"] += 1
                continue
            if after is not None and year < after:
                stats["date_skipped"] += 1
                continue
            full_text, is_blank = fstore.format_raw_review_text(row)
            if is_blank:
                stats["blank_skipped"] += 1
                continue
            rid = str(row.get("review_id", index))
            if rid in done_ids:
                stats["already_done"] += 1
                continue
            is_long = len(full_text.split()) > long_words
            user_id = str(row.get("reviewerID", row.get("user_id", "")))
            item_id = str(row.get("asin", row.get("item_id", "")))
            rating = float(row.get("overall", row.get("rating", 0.0)))
            records.append((rid, full_text, user_id, item_id, rating, ts, is_long))
            stats["missing"] += 1
            if is_long:
                stats["missing_long"] += 1
    return records, stats


def _write_shards(
    shards_dir: Path,
    records: list[tuple[str, str, str, str, float, int, bool]],
    *,
    dataset_id: str,
    shard_size: int,
    long_words: int,
) -> int:
    reviews_dir = shards_dir / "reviews"
    smoke_dir = shards_dir / "smoke"
    reviews_dir.mkdir(parents=True, exist_ok=True)
    smoke_dir.mkdir(parents=True, exist_ok=True)
    normal = sorted((r for r in records if not r[6]), key=lambda r: r[0])
    long_recs = sorted((r for r in records if r[6]), key=lambda r: r[0])

    hashes: dict[str, str] = {}
    with (shards_dir / "manifest.tsv").open("w", encoding="utf-8", newline="") as mfh:
        writer = csv.writer(mfh, delimiter="\t")
        writer.writerow(
            [
                "shard",
                "is_long",
                "review_id",
                "user_id",
                "item_id",
                "rating",
                "timestamp",
            ]
        )
        for marker, group in (("n", normal), ("L", long_recs)):
            for batch in batched(group, shard_size):
                shard_name = f"{len(hashes):05d}-{marker}"
                shard_path = reviews_dir / f"{shard_name}.jsonl"
                with shard_path.open("w", encoding="utf-8") as sfh:
                    for rid, text, user_id, item_id, rating, ts, is_long in batch:
                        writer.writerow(
                            [
                                shard_name,
                                int(is_long),
                                rid,
                                user_id,
                                item_id,
                                rating,
                                ts,
                            ]
                        )
                        sfh.write(
                            json.dumps(
                                {"review_id": rid, "text": text}, ensure_ascii=False
                            )
                            + "\n"
                        )
                hashes[shard_path.name] = _file_sha256(shard_path)

    (shards_dir / "shards.sha256").write_text(
        "".join(f"{digest}  reviews/{name}\n" for name, digest in hashes.items()),
        encoding="utf-8",
    )
    smoke_pool = normal[:SMOKE_REVIEWS] or records[:SMOKE_REVIEWS]
    with (smoke_dir / "smoke.jsonl").open("w", encoding="utf-8") as fh:
        for rid, text, *_ in smoke_pool:
            fh.write(
                json.dumps({"review_id": rid, "text": text}, ensure_ascii=False) + "\n"
            )
    (shards_dir / "provenance.json").write_text(
        json.dumps(
            {
                "dataset_id": dataset_id,
                "total_shards": len(hashes),
                "total_reviews": len(records),
                "normal_reviews": len(normal),
                "long_reviews": len(long_recs),
                "shard_size": shard_size,
                "long_words": long_words,
                "created_at": _now_iso(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return len(hashes)


def _check_recipe_name_conflict(
    store_root: Path, recipe_id: str, recipe_name: str
) -> None:
    if not fstore.RECIPE_NAME_RE.fullmatch(recipe_name):
        raise ValueError(
            f"Invalid recipe_name {recipe_name!r}; expected lowercase slug matching "
            f"{fstore.RECIPE_NAME_RE.pattern}"
        )
    existing = fstore._load_registry_rows(store_root, "recipes")
    for row in existing:
        if row["recipe_name"] == recipe_name and row["recipe_id"] != recipe_id:
            raise ValueError(
                f"recipe_name {recipe_name!r} is already assigned to recipe "
                f"{row['recipe_id'][:12]} (got {recipe_id[:12]}). Choose a unique recipe_name."
            )
        if row["recipe_id"] == recipe_id and row["recipe_name"] != recipe_name:
            raise ValueError(
                f"recipe {recipe_id[:12]} is already named {row['recipe_name']!r} "
                f"(got {recipe_name!r}). recipe_name aliases are immutable."
            )


def _render_scripts(
    run_dir: Path,
    manifest: dict[str, Any],
    model_meta: dict[str, Any],
) -> None:
    scripts_dir = run_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    compute: list[str] = manifest["compute"]
    shards_dir = Path(manifest["shards_dir"])
    run_id = manifest["run_id"]
    dataset_id = manifest["dataset_id"]
    model_id = f"{manifest['model_name']}-{manifest['runtime_version']}"
    model_file = str(model_meta.get("file") or "Clef-Flash-Q4_K_M.gguf")
    model_sha256 = manifest["model_weights_sha256"]
    max_words = int(manifest["max_words"])
    fleet_workers = int(manifest["fleet_workers"])
    fleet_hours = int(manifest["fleet_hours"])
    slurm_hours = int(manifest["slurm_hours"])
    total_shards = int(manifest["total_shards"])
    slurm_nodes = [c for c in compute if c != "3060"]

    if "3060" in compute:
        pilot_cmd = _fleet_worker_cmd(
            run_dir=run_dir,
            shards_dir=shards_dir,
            dataset_id=dataset_id,
            model_id=model_id,
            model_file=model_file,
            model_sha256=model_sha256,
            max_words=max_words,
            limit_sec=1800,
            smoke_only=True,
        )
        pilot_jobs = [
            {
                "name": f"{run_id}-pilot-ref",
                "cmd": pilot_cmd,
                "workdir": _to_lab_path(run_dir),
                "priority": -100,
                "ping_interval_sec": 30,
            }
        ]
        (scripts_dir / "pilot.json").write_text(
            json.dumps(pilot_jobs, indent=2) + "\n", encoding="utf-8"
        )
        fleet_limit = max(600, fleet_hours * 3600 - 600)
        fleet_cmd = _fleet_worker_cmd(
            run_dir=run_dir,
            shards_dir=shards_dir,
            dataset_id=dataset_id,
            model_id=model_id,
            model_file=model_file,
            model_sha256=model_sha256,
            max_words=max_words,
            limit_sec=fleet_limit,
            smoke_only=False,
        )
        fleet_jobs = [
            {
                "name": f"{run_id}-w{i:02d}",
                "cmd": fleet_cmd,
                "workdir": _to_lab_path(run_dir),
                "priority": -100,
                "ping_interval_sec": 30,
            }
            for i in range(1, fleet_workers + 1)
        ]
        (scripts_dir / "fleet.json").write_text(
            json.dumps(fleet_jobs, indent=2) + "\n", encoding="utf-8"
        )

    if slurm_nodes:
        first_node = slurm_nodes[0]
        pilot_renderer = (
            _render_slurm_3090 if first_node == "opus0" else _render_slurm_3080
        )
        pilot_sbatch = scripts_dir / "pilot.sbatch"
        pilot_sbatch.write_text(
            pilot_renderer(
                run_id=run_id,
                run_dir=run_dir,
                shards_dir=shards_dir,
                dataset_id=dataset_id,
                model_id=model_id,
                model_file=model_file,
                model_sha256=model_sha256,
                max_words=max_words,
                slurm_hours=1,
                total_shards=total_shards,
                smoke_only=True,
            ),
            encoding="utf-8",
        )
        pilot_sbatch.chmod(0o755)

    if "opus0" in slurm_nodes:
        s3090 = scripts_dir / "slurm-3090.sbatch"
        s3090.write_text(
            _render_slurm_3090(
                run_id=run_id,
                run_dir=run_dir,
                shards_dir=shards_dir,
                dataset_id=dataset_id,
                model_id=model_id,
                model_file=model_file,
                model_sha256=model_sha256,
                max_words=max_words,
                slurm_hours=slurm_hours,
                total_shards=total_shards,
            ),
            encoding="utf-8",
        )
        s3090.chmod(0o755)

    if any(n in slurm_nodes for n in ("opus1", "opus2", "opus3")):
        s3080 = scripts_dir / "slurm-3080.sbatch"
        s3080.write_text(
            _render_slurm_3080(
                run_id=run_id,
                run_dir=run_dir,
                shards_dir=shards_dir,
                dataset_id=dataset_id,
                model_id=model_id,
                model_file=model_file,
                model_sha256=model_sha256,
                max_words=max_words,
                slurm_hours=slurm_hours,
                total_shards=total_shards,
            ),
            encoding="utf-8",
        )
        s3080.chmod(0o755)


def _compute_run_identity(
    *,
    store_root: Path,
    dataset: str,
    features_path: Path,
    state_file: Path,
    recipe_name: str,
    select: list[str] | None,
    model_metadata_path: Path | None,
    model_name: str | None,
    max_words: int,
) -> tuple[str, list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    dataset_id = fstore.resolve_dataset(store_root, dataset)
    selected_features = schema.load_features(features_path, selected=select)
    model_meta = _load_model_metadata(model_metadata_path)
    tmp_meta = {"features": selected_features}
    # Compute identity over the exact selected features written into the run dir.
    import tempfile

    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", encoding="utf-8", delete=False
    ) as fh:
        json.dump(tmp_meta, fh, indent=2, ensure_ascii=False)
        tmp_path = Path(fh.name)
    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", encoding="utf-8", delete=False
    ) as mfh:
        json.dump(model_meta, mfh, indent=2, ensure_ascii=False)
        tmp_meta_path = Path(mfh.name)
    try:
        identity = fstore.resolve_recipe_identity(
            features_json=tmp_path,
            state_file=state_file,
            model_metadata=tmp_meta_path,
            model_name=model_name,
            max_words=max_words,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
        tmp_meta_path.unlink(missing_ok=True)
    _check_recipe_name_conflict(store_root, identity["recipe_id"], recipe_name)
    return dataset_id, selected_features, model_meta, identity


def prepare(
    *,
    run_id: str,
    dataset: str,
    features_path: Path,
    state_file: Path,
    recipe_name: str,
    recipe_description: str = "",
    select: list[str] | None = None,
    compute: str | list[str] = "all",
    raw_path: Path | None = None,
    shards_dir: Path | None = None,
    before: int | None = None,
    after: int | None = None,
    shard_size: int = DEFAULT_SHARD_SIZE,
    long_words: int = DEFAULT_LONG_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    model_metadata: Path | None = None,
    model_name: str | None = None,
    fleet_workers: int = 17,
    fleet_hours: int = 6,
    slurm_hours: int = 48,
    extract_root: Path | None = None,
    store_root: Path | None = None,
    skip_raw_sha: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stage one extraction run directory under ``<extract_root>/<run_id>/``."""
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError(
            f"Invalid run_id {run_id!r}; expected slug matching {RUN_ID_RE.pattern}"
        )
    if shard_size <= 0 or max_words <= 0 or long_words <= 0:
        raise ValueError("shard_size, max_words, and long_words must be positive")
    root = extract_root if extract_root is not None else DEFAULT_EXTRACT_ROOT
    sroot = store_root if store_root is not None else default_store_root()
    pools = parse_compute(compute)
    dataset_id, selected_features, model_meta, identity = _compute_run_identity(
        store_root=sroot,
        dataset=dataset,
        features_path=features_path,
        state_file=state_file,
        recipe_name=recipe_name,
        select=select,
        model_metadata_path=model_metadata,
        model_name=model_name,
        max_words=max_words,
    )
    run_dir = root / run_id
    if not dry_run and run_dir.exists():
        raise FileExistsError(
            f"Run directory already exists: {run_dir}. Use a new --run-id or resume with 'launch'/'watch'/'run'."
        )

    done_ids = fstore.find_done_reviews_for_recipe(
        sroot, dataset_id, identity["recipe_id"], identity["feature_ids"]
    )

    if shards_dir is not None:
        shard_files = sorted((shards_dir / "reviews").glob("*.jsonl"))
        if not shard_files:
            raise ValueError(f"No *.jsonl shards found in {shards_dir / 'reviews'}")
        total_shards = len(shard_files)
        missing_reviews = sum(
            sum(1 for line in sf.open("r", encoding="utf-8") if line.strip())
            for sf in shard_files
        )
        scan_stats = {
            "reused_shards_dir": str(shards_dir),
            "already_done": len(done_ids),
        }
        target_shards_dir = run_dir.resolve() / "shards"
        records: list[tuple[str, str, str, str, float, int, bool]] = []
    else:
        ds_rows = {
            r["dataset_id"]: r for r in fstore._load_registry_rows(sroot, "datasets")
        }
        ds_row = ds_rows.get(dataset_id, {})
        resolved_raw = (
            raw_path if raw_path is not None else Path(ds_row.get("raw_path", ""))
        )
        expected_sha = "" if raw_path is not None else str(ds_row.get("raw_sha256", ""))
        records, scan_stats = _scan_missing_reviews(
            resolved_raw,
            expected_sha256=expected_sha,
            skip_raw_sha=skip_raw_sha,
            done_ids=done_ids,
            before=before,
            after=after,
            long_words=long_words,
        )
        missing_reviews = len(records)
        total_shards = (
            missing_reviews - scan_stats["missing_long"] + shard_size - 1
        ) // shard_size + (scan_stats["missing_long"] + shard_size - 1) // shard_size
        target_shards_dir = (run_dir / "shards").resolve()

    summary: dict[str, Any] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "dataset_id": dataset_id,
        "recipe_id": identity["recipe_id"],
        "recipe_name": recipe_name,
        "recipe_description": recipe_description,
        "model_name": identity["model_name"],
        "model_weights_sha256": identity["model_weights_sha256"],
        "runtime_version": identity["runtime_version"],
        "feature_ids": identity["feature_ids"],
        "compute": pools,
        "fleet_workers": fleet_workers,
        "fleet_hours": fleet_hours,
        "slurm_hours": slurm_hours,
        "before": before,
        "after": after,
        "shard_size": shard_size,
        "long_words": long_words,
        "max_words": max_words,
        "shards_dir": str(target_shards_dir),
        "total_shards": total_shards,
        "missing_reviews": missing_reviews,
        "scan_stats": scan_stats,
        "store_root": str(sroot.resolve()),
        "created_at": _now_iso(),
    }
    if dry_run:
        summary["dry_run"] = True
        return summary

    for sub in (
        "out",
        "claims",
        "failed",
        "failed.old",
        "tmp",
        "logs",
        "smoke",
        "scripts",
    ):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    (run_dir / "features.json").write_text(
        json.dumps({"features": selected_features}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    shutil.copyfile(state_file, run_dir / "state.txt")
    (run_dir / "model-metadata.json").write_text(
        json.dumps(model_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _freeze_extraction_code(run_dir)

    if shards_dir is not None:
        rel_target = os.path.relpath(shards_dir.resolve(), run_dir.resolve())
        os.symlink(rel_target, run_dir / "shards")
        summary["scan_stats"]["shards_symlink_target"] = rel_target
    elif records:
        actual_shards = _write_shards(
            target_shards_dir,
            records,
            dataset_id=dataset_id,
            shard_size=shard_size,
            long_words=long_words,
        )
        summary["total_shards"] = actual_shards
    else:
        summary["total_shards"] = 0

    (run_dir / "run.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if summary["total_shards"] > 0:
        _render_scripts(run_dir, summary, model_meta)
    return summary


def _count_run_state(
    run_dir: Path, *, max_failures: int = DEFAULT_MAX_FAILURES
) -> dict[str, int]:
    out_dir = run_dir / "out"
    claims_dir = run_dir / "claims"
    failed_dir = run_dir / "failed"
    out_done = (
        sum(
            1
            for name in os.listdir(out_dir)
            if (out_dir / name / "answers.jsonl.gz").is_file()
        )
        if out_dir.is_dir()
        else 0
    )
    claims = len(list(claims_dir.iterdir())) if claims_dir.is_dir() else 0
    fail_counts: dict[str, int] = {}
    failed_files = 0
    if failed_dir.is_dir():
        for entry in failed_dir.iterdir():
            failed_files += 1
            stem = entry.name.split(".", 1)[0]
            fail_counts[stem] = fail_counts.get(stem, 0) + 1
    perm_failed = sum(1 for c in fail_counts.values() if c >= max_failures)
    return {
        "out_done": out_done,
        "claims": claims,
        "failed_files": failed_files,
        "perm_failed": perm_failed,
    }


def _record_submission(run_dir: Path, text: str) -> None:
    with (run_dir / "submitted-jobs.txt").open("a", encoding="utf-8") as fh:
        fh.write(f"[{_now_iso()}] {text.strip()}\n")


def _submit_cmd(
    cmd: list[str], *, run_dir: Path, dry_run: bool
) -> subprocess.CompletedProcess[str] | None:
    print("+ " + " ".join(cmd), flush=True)
    if dry_run:
        return None
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = (res.stdout + "\n" + res.stderr).strip()
    if combined:
        print(combined, flush=True)
    _record_submission(run_dir, f"rc={res.returncode} {' '.join(cmd)} :: {combined}")
    return res


def launch(
    run_dir: Path,
    *,
    dry_run: bool = False,
    skip_pilot: bool = False,
    pilot_timeout: int = 1800,
    queue_bin: str = DEFAULT_QUEUE_BIN,
    poll_sec: float = 10.0,
) -> dict[str, Any]:
    """Run smoke pilot if needed, then submit all configured compute pools."""
    manifest = load_run_manifest(run_dir)
    total_shards = int(manifest["total_shards"])
    if total_shards == 0:
        print("0 shards to extract; skipping launch.", flush=True)
        return {"launched": False, "reason": "no_shards"}

    run_id = manifest["run_id"]
    compute: list[str] = manifest["compute"]
    slurm_nodes = [c for c in compute if c != "3060"]
    scripts_dir = run_dir / "scripts"
    ref_path = run_dir / "smoke" / "reference" / "answers.jsonl.gz"

    if not skip_pilot and not (ref_path.is_file() and ref_path.stat().st_size > 0):
        if "3060" in compute:
            pilot_cmd = [queue_bin, "submit", str(scripts_dir / "pilot.json")]
        else:
            pilot_cmd = [
                "sbatch",
                f"--job-name={run_id}-pilot",
                f"--nodelist={slurm_nodes[0]}",
                str(scripts_dir / "pilot.sbatch"),
            ]
        res = _submit_cmd(pilot_cmd, run_dir=run_dir, dry_run=dry_run)
        if not dry_run:
            if res is None or res.returncode != 0:
                raise RuntimeError(f"Pilot submission failed: {' '.join(pilot_cmd)}")
            deadline = time.monotonic() + pilot_timeout
            print(f"Waiting for smoke reference: {ref_path}", flush=True)
            while not (ref_path.is_file() and ref_path.stat().st_size > 0):
                if (run_dir / "STOP").exists():
                    print("STOP flag detected during pilot wait.", flush=True)
                    return {"launched": False, "reason": "stopped"}
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out after {pilot_timeout}s waiting for {ref_path}"
                    )
                time.sleep(poll_sec)
            print("Smoke reference ready.", flush=True)

    submitted: list[str] = []
    for node in slurm_nodes:
        sbatch_file = "slurm-3090.sbatch" if node == "opus0" else "slurm-3080.sbatch"
        cmd = [
            "sbatch",
            f"--job-name={run_id}-{node}",
            f"--nodelist={node}",
            str(scripts_dir / sbatch_file),
        ]
        res = _submit_cmd(cmd, run_dir=run_dir, dry_run=dry_run)
        if dry_run or (res is not None and res.returncode == 0):
            submitted.append(node)

    if "3060" in compute:
        cmd = [queue_bin, "submit", str(scripts_dir / "fleet.json")]
        res = _submit_cmd(cmd, run_dir=run_dir, dry_run=dry_run)
        if dry_run or (res is not None and res.returncode == 0):
            submitted.append("3060")

    return {"launched": True, "submitted": submitted, "dry_run": dry_run}


def _active_slurm_count(job_name: str) -> int:
    user = os.environ.get("USER", "")
    cmd = ["squeue", "-h", "-n", job_name]
    if user:
        cmd[1:1] = ["-u", user]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return 0
    return sum(1 for line in res.stdout.splitlines() if line.strip())


def _active_fleet_count(run_dir: Path, run_id: str, queue_bin: str) -> int:
    submitted_path = run_dir / "submitted-jobs.txt"
    job_ids: set[str] = set()
    if submitted_path.is_file():
        text = submitted_path.read_text(encoding="utf-8")
        for m in re.finditer(r"submitted job\s+(\S+)\s+", text):
            job_ids.add(m.group(1))
    res = subprocess.run([queue_bin, "ls"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return 0
    count = 0
    for line in res.stdout.splitlines():
        if "running" not in line and "queued" not in line:
            continue
        if f"{run_id}-w" in line:
            count += 1
            continue
        if any(f" {jid} " in line or f"│ {jid} │" in line for jid in job_ids):
            count += 1
    return count


def _clear_transient_failures(run_dir: Path, log_fn) -> None:
    failed_dir = run_dir / "failed"
    if not failed_dir.is_dir():
        return
    archive = run_dir / "failed.old"
    for entry in list(failed_dir.glob("*.lab007-14-*")):
        try:
            body = entry.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "FileNotFoundError" in body:
            archive.mkdir(parents=True, exist_ok=True)
            shutil.move(str(entry), str(archive / entry.name))
            log_fn(f"auto-cleared transient lab007-14 FileNotFoundError: {entry.name}")


def watch(
    run_dir: Path,
    *,
    interval: int = 300,
    max_restarts: int = 10,
    until: str | None = None,
    queue_bin: str = DEFAULT_QUEUE_BIN,
    max_failures: int = DEFAULT_MAX_FAILURES,
) -> int:
    """Monitor extraction progress and relaunch stopped pools up to max_restarts."""
    manifest = load_run_manifest(run_dir)
    run_id = manifest["run_id"]
    total_shards = int(manifest["total_shards"])
    compute: list[str] = manifest["compute"]
    slurm_nodes = [c for c in compute if c != "3060"]
    scripts_dir = run_dir / "scripts"
    ref_path = run_dir / "smoke" / "reference" / "answers.jsonl.gz"

    cutoff: float | None = None
    if until:
        dt = datetime.fromisoformat(until)
        cutoff = dt.timestamp()

    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "watch.log"

    def log(msg: str) -> None:
        line = f"[{_now_iso()}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    restarts: dict[str, int] = {node: 0 for node in slurm_nodes}
    fleet_restarts = 0
    last_out_done = -1
    log(
        f"watch start run_id={run_id} compute={','.join(compute)} "
        f"interval={interval}s max_restarts={max_restarts} until={until or 'none'}"
    )

    while True:
        if (run_dir / "STOP").exists():
            log("STOP flag present; exiting")
            return 0

        _clear_transient_failures(run_dir, log)
        state = _count_run_state(run_dir, max_failures=max_failures)
        out_done = state["out_done"]
        perm_failed = state["perm_failed"]

        if last_out_done >= 0 and out_done > last_out_done:
            fleet_restarts = 0
            for node in slurm_nodes:
                restarts[node] = 0
        last_out_done = out_done

        if out_done + perm_failed >= total_shards:
            if perm_failed > 0:
                log(
                    f"complete with skipped failed shards "
                    f"out={out_done}/{total_shards} perm_failed={perm_failed}; exiting"
                )
            else:
                log(f"complete out={out_done}/{total_shards}; exiting")
            return 0

        if cutoff is not None and time.time() >= cutoff:
            log(
                f"reached cutoff {until} "
                f"(out={out_done}/{total_shards} perm_failed={perm_failed}); exiting"
            )
            return 0

        free_bytes = shutil.disk_usage(run_dir).free
        if free_bytes <= DISK_GUARD_BYTES:
            log(f"disk guard active (free={free_bytes} <= {DISK_GUARD_BYTES}); waiting")
            time.sleep(interval)
            continue

        if not (ref_path.is_file() and ref_path.stat().st_size > 0):
            log("missing smoke reference; waiting")
            time.sleep(interval)
            continue

        active_jobs = 0
        can_restart = False

        for node in slurm_nodes:
            jname = f"{run_id}-{node}"
            cnt = _active_slurm_count(jname)
            if cnt == 0:
                if restarts[node] < max_restarts:
                    can_restart = True
                    restarts[node] += 1
                    sbatch_file = (
                        "slurm-3090.sbatch" if node == "opus0" else "slurm-3080.sbatch"
                    )
                    res = _submit_cmd(
                        [
                            "sbatch",
                            f"--job-name={jname}",
                            f"--nodelist={node}",
                            str(scripts_dir / sbatch_file),
                        ],
                        run_dir=run_dir,
                        dry_run=False,
                    )
                    rc = res.returncode if res is not None else -1
                    log(f"relaunch {jname} (#{restarts[node]}/{max_restarts}) rc={rc}")
                    if rc == 0:
                        active_jobs += 1
                else:
                    log(f"{jname} not running, max_restarts={max_restarts} reached")
            else:
                active_jobs += cnt

        if "3060" in compute:
            fcnt = _active_fleet_count(run_dir, run_id, queue_bin)
            target_fleet = int(manifest.get("fleet_workers", 17))
            remaining = max(0, total_shards - out_done - perm_failed)
            desired = min(target_fleet, remaining)
            if fcnt < desired:
                if fleet_restarts < max_restarts:
                    can_restart = True
                    fleet_restarts += 1
                    need = desired - fcnt
                    fleet_path = scripts_dir / "fleet.json"
                    fleet_jobs = json.loads(fleet_path.read_text(encoding="utf-8"))
                    topup_jobs = fleet_jobs[:need] if need < len(fleet_jobs) else fleet_jobs
                    topup_path = scripts_dir / "fleet-topup.json"
                    topup_path.write_text(
                        json.dumps(topup_jobs, indent=2) + "\n", encoding="utf-8"
                    )
                    res = _submit_cmd(
                        [queue_bin, "submit", str(topup_path)],
                        run_dir=run_dir,
                        dry_run=False,
                    )
                    rc = res.returncode if res is not None else -1
                    log(
                        f"top-up fleet +{len(topup_jobs)} "
                        f"(active={fcnt}/{desired}, #{fleet_restarts}/{max_restarts}) rc={rc}"
                    )
                    active_jobs += fcnt + (len(topup_jobs) if rc == 0 else 0)
                else:
                    log(
                        f"fleet below target ({fcnt}/{desired}), "
                        f"max_restarts={max_restarts} reached"
                    )
                    active_jobs += fcnt
            else:
                active_jobs += fcnt

        if active_jobs == 0 and not can_restart:
            log(
                f"all workers exhausted max_restarts with 0 active jobs "
                f"(out={out_done}/{total_shards} perm_failed={perm_failed}); exiting"
            )
            return 1

        log(
            f"tick out={out_done}/{total_shards} perm_failed={perm_failed} "
            f"free_gb={free_bytes // 2**30} active={active_jobs}"
        )
        time.sleep(interval)


def status(run_dir: Path, *, queue_bin: str = DEFAULT_QUEUE_BIN) -> str:
    """Return human-readable status summary for one extraction run."""
    manifest = load_run_manifest(run_dir)
    state = _count_run_state(run_dir)
    free_gb = shutil.disk_usage(run_dir).free / 2**30
    stop_flag = "YES" if (run_dir / "STOP").exists() else "NO"
    lines = [
        f"Run:       {manifest['run_id']} ({run_dir})",
        f"Dataset:   {manifest['dataset_id']}",
        f"Recipe:    {manifest['recipe_name']} ({manifest['recipe_id'][:12]})",
        f"Compute:   {','.join(manifest['compute'])}",
        (
            f"Progress:  {state['out_done']} / {manifest['total_shards']} shards  "
            f"claims={state['claims']}  failed={state['failed_files']} "
            f"(perm={state['perm_failed']})"
        ),
        f"STOP:      {stop_flag}   free={free_gb:.1f} GiB",
    ]
    if shutil.which("squeue"):
        for node in (c for c in manifest["compute"] if c != "3060"):
            cnt = _active_slurm_count(f"{manifest['run_id']}-{node}")
            lines.append(f"Slurm {node}: {cnt} active")
    if "3060" in manifest["compute"] and Path(queue_bin).exists():
        fcnt = _active_fleet_count(run_dir, manifest["run_id"], queue_bin)
        lines.append(f"Fleet 3060: {fcnt} active")
    return "\n".join(lines)


def stop(run_dir: Path) -> Path:
    """Create the STOP flag for graceful worker shutdown."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    flag = run_dir / "STOP"
    flag.write_text(f"stopped at {_now_iso()}\n", encoding="utf-8")
    return flag


def ingest(
    run_dir: Path,
    *,
    allow_partial: bool = False,
    notes: str = "",
    store_root: Path | None = None,
) -> dict[str, Any]:
    """Ingest completed shard outputs from ``run_dir/out`` into the feature store."""
    manifest = load_run_manifest(run_dir)
    state = _count_run_state(run_dir)
    total_shards = int(manifest["total_shards"])
    if state["out_done"] == 0:
        raise ValueError(f"No completed shards found in {run_dir / 'out'}")
    if state["out_done"] + state["perm_failed"] < total_shards and not allow_partial:
        raise ValueError(
            f"Run is incomplete ({state['out_done']} done, {state['perm_failed']} perm failed, "
            f"{total_shards} total). Finish extraction first or pass --allow-partial."
        )
    sroot = store_root if store_root is not None else Path(manifest["store_root"])
    result = fstore.ingest_run(
        root=sroot,
        dataset_id=manifest["dataset_id"],
        run_id=manifest["run_id"],
        out_dir=run_dir / "out",
        features_json=run_dir / "features.json",
        state_file=run_dir / "state.txt",
        model_metadata=run_dir / "model-metadata.json",
        model_name=manifest["model_name"],
        recipe_name=manifest["recipe_name"],
        recipe_description=manifest.get("recipe_description", ""),
        shard_suffix="",
        max_words=int(manifest["max_words"]),
        notes=notes,
    )
    if state["perm_failed"] > 0:
        result["perm_failed_shards"] = state["perm_failed"]
        print(
            f"WARNING: ingested with {state['perm_failed']} permanently failed shard(s) skipped.",
            file=sys.stderr,
        )
    (run_dir / "ingest-result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def run_e2e(
    *,
    run_id: str,
    dataset: str,
    features_path: Path,
    state_file: Path,
    recipe_name: str,
    recipe_description: str = "",
    select: list[str] | None = None,
    compute: str | list[str] = "all",
    raw_path: Path | None = None,
    shards_dir: Path | None = None,
    before: int | None = None,
    after: int | None = None,
    shard_size: int = DEFAULT_SHARD_SIZE,
    long_words: int = DEFAULT_LONG_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    model_metadata: Path | None = None,
    model_name: str | None = None,
    fleet_workers: int = 17,
    fleet_hours: int = 6,
    slurm_hours: int = 48,
    extract_root: Path | None = None,
    store_root: Path | None = None,
    skip_raw_sha: bool = False,
    dry_run: bool = False,
    interval: int = 300,
    max_restarts: int = 10,
    until: str | None = None,
    pilot_timeout: int = 1800,
    no_ingest: bool = False,
    queue_bin: str = DEFAULT_QUEUE_BIN,
) -> dict[str, Any]:
    """Run prepare -> launch -> watch -> ingest as one resumable command."""
    root = extract_root if extract_root is not None else DEFAULT_EXTRACT_ROOT
    sroot = store_root if store_root is not None else default_store_root()
    run_dir = root / run_id
    if (run_dir / "run.json").is_file() and not dry_run:
        manifest = load_run_manifest(run_dir)
        dataset_id, _, _, identity = _compute_run_identity(
            store_root=sroot,
            dataset=dataset,
            features_path=features_path,
            state_file=state_file,
            recipe_name=recipe_name,
            select=select,
            model_metadata_path=model_metadata,
            model_name=model_name,
            max_words=max_words,
        )
        if (
            manifest["dataset_id"] != dataset_id
            or manifest["recipe_id"] != identity["recipe_id"]
        ):
            raise ValueError(
                f"Existing run {run_id!r} does not match dataset/recipe "
                f"({manifest['dataset_id']} / {manifest['recipe_id'][:12]} != "
                f"{dataset_id} / {identity['recipe_id'][:12]})."
            )
        print(f"Resuming existing run: {run_dir}", flush=True)
    else:
        manifest = prepare(
            run_id=run_id,
            dataset=dataset,
            features_path=features_path,
            state_file=state_file,
            recipe_name=recipe_name,
            recipe_description=recipe_description,
            select=select,
            compute=compute,
            raw_path=raw_path,
            shards_dir=shards_dir,
            before=before,
            after=after,
            shard_size=shard_size,
            long_words=long_words,
            max_words=max_words,
            model_metadata=model_metadata,
            model_name=model_name,
            fleet_workers=fleet_workers,
            fleet_hours=fleet_hours,
            slurm_hours=slurm_hours,
            extract_root=root,
            store_root=sroot,
            skip_raw_sha=skip_raw_sha,
            dry_run=dry_run,
        )
        if dry_run:
            return manifest

    if int(manifest["total_shards"]) == 0:
        print("0 missing reviews — nothing to extract.", flush=True)
        return {"run_id": run_id, "stage": "noop", "total_shards": 0}

    launch_res = launch(
        run_dir,
        pilot_timeout=pilot_timeout,
        queue_bin=queue_bin,
    )
    if not launch_res.get("launched"):
        return {"run_id": run_id, "stage": "stopped", **launch_res}

    rc = watch(
        run_dir,
        interval=interval,
        max_restarts=max_restarts,
        until=until,
        queue_bin=queue_bin,
    )
    state = _count_run_state(run_dir)
    total_shards = int(manifest["total_shards"])
    if rc == 0 and state["out_done"] + state["perm_failed"] >= total_shards:
        if state["out_done"] > 0 and not no_ingest:
            ing = ingest(run_dir, store_root=sroot)
            return {"run_id": run_id, "stage": "ingested", "ingest": ing}
        return {"run_id": run_id, "stage": "complete", **state}

    print(
        f"Run paused (rc={rc}, out={state['out_done']}/{total_shards}, "
        f"perm_failed={state['perm_failed']}). Resume with:\n"
        f"  recsysup extract watch {run_id}\n"
        f"Or ingest partial results with:\n"
        f"  recsysup extract ingest {run_id} --allow-partial",
        flush=True,
    )
    return {"run_id": run_id, "stage": "paused", "watch_rc": rc, **state}
