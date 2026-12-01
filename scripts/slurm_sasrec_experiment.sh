#!/bin/bash
#SBATCH --job-name=sasrec007
#SBATCH --partition=student-nvidia
#SBATCH --exclude=opus0,opus1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --no-requeue

set -euo pipefail
task_artifacts=$1
task_phase=$2
export PYTHONPATH="$task_artifacts/source/src:$task_artifacts/encoder-deps"
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
export TMPDIR="/tmp/recsys007-${SLURM_JOB_ID}"
mkdir -p "$TMPDIR"
trap 'rm -rf -- "$TMPDIR"' EXIT
task_python=/Ziob/333490/recsys-research/research/experiments/011-mixed-profiles/artifacts/venv/bin/python
task_raw=/Ziob/333490/recsys-research/research/experiments/011-mixed-profiles/artifacts/preparation/Musical_Instruments_5.json.gz
if [[ "$task_phase" == pilot ]]; then
    task_seconds=3600
    task_flags=(--pilot-only)
elif [[ "$task_phase" == full ]]; then
    task_seconds=21600
    task_flags=(--skip-pilot)
else
    exit 2
fi
# Enforce the absolute user budget even if the allocation starts late.
task_remaining=$(( $(date -u -d '2026-12-01 03:42:35' +%s) - $(date -u +%s) ))
if (( task_remaining <= 0 )); then
    exit 3
fi
if (( task_remaining < task_seconds )); then
    task_seconds=$task_remaining
fi
cd "$task_artifacts/source"
timeout --signal=TERM --kill-after=30s "$task_seconds" \
    "$task_python" -u -m recsysup.training.sasrec_experiment \
    --artifact-root "$task_artifacts" --raw-path "$task_raw" \
    --max-seconds "$task_seconds" --deadline-utc '2026-12-01T03:42:35+00:00' \
    "${task_flags[@]}"
