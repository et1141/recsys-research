#!/bin/bash
#SBATCH --job-name=012-train
#SBATCH --partition=student-nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
set -euo pipefail
CODE=$1
EXP=$2
export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$EXP/runs.tsv")
IFS=$'\t' read -r MODEL VARIANT CONFIG <<< "$LINE"
test -n "$MODEL" && test -f "$CONFIG"
echo "task=$SLURM_ARRAY_TASK_ID model=$MODEL variant=$VARIANT host=$(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
cd "$CODE"
.venv/bin/python -u -m recsysup.training.recbole_run \
  --model "$MODEL" --config "$CONFIG" \
  --experiment 012-lightgcn-profile-loss --variant "$VARIANT" \
  --protocol amazon-instruments-recbole-v1 --protocol-version 1 \
  --dataset-version v1 --output "$(dirname "$EXP")" --wandb offline
