#!/bin/bash
#SBATCH --job-name=sasrec007-quick
#SBATCH --partition=student-cpu
#SBATCH --exclude=opus0,opus1
#SBATCH --nodelist=opus2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --signal=B:TERM@90
#SBATCH --no-requeue

set -euo pipefail
task_artifacts=$1
export PYTHONPATH="$task_artifacts/source/src:$task_artifacts/encoder-deps"
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TOKENIZERS_PARALLELISM=false
task_python=/Ziob/333490/recsys-research/research/experiments/011-mixed-profiles/artifacts/venv/bin/python
task_raw=/Ziob/333490/recsys-research/research/experiments/011-mixed-profiles/artifacts/preparation/Musical_Instruments_5.json.gz
task_remaining=$(( $(date -u -d '2026-12-01 03:42:35' +%s) - $(date -u +%s) - 30 ))
if (( task_remaining <= 0 )); then
    exit 3
fi
if (( task_remaining > 3510 )); then
    task_remaining=3510
fi
cd "$task_artifacts/parallel-source"
timeout --signal=TERM --kill-after=30s "$task_remaining" \
    "$task_python" -u scripts/sasrec_parallel.py \
    --artifact-root "$task_artifacts" --python "$task_python" --raw-path "$task_raw" \
    --review "$task_artifacts/parallel-launch-review.json" \
    --deadline-utc '2026-12-01T03:42:35+00:00' --concurrency 4 --quick
