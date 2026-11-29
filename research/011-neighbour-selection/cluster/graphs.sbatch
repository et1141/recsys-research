#!/bin/bash
#SBATCH --job-name=011-graphs
#SBATCH --partition=student-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
# Usage: sbatch --output=<exp>/logs/graphs-%j.log graphs.sbatch <code-dir> <exp-dir>
set -euo pipefail
CODE=$1
EXP=$2
cd "$CODE"
mkdir -p "$EXP/graphs"
while IFS=$'\t' read -r graph options; do
  if [[ -e "$graph" ]]; then
    echo "exists: $graph"
    continue
  fi
  echo "build: $graph ($options)"
  # shellcheck disable=SC2086
  .venv/bin/python -m recsysup.data.profile_neighbours \
    "$EXP/inputs/profiles.npz" "$graph" $options > "${graph%.npz}.json"
done < "$EXP/graphs.tsv"
echo GRAPHS_OK
