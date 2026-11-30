#!/bin/bash
#SBATCH --job-name=012-pilot
#SBATCH --partition=student-nvidia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:10:00
set -euo pipefail
CODE=$1
EXP=$2
export PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export WANDB_MODE=disabled
cd "$CODE"
.venv/bin/python -u research/experiments/012-lightgcn-profile-loss/cluster/pilot.py "$EXP"
