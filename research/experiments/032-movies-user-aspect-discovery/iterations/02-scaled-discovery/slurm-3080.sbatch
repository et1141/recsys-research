#!/usr/bin/env bash
#SBATCH --job-name=exp032-i2-pilot
#SBATCH --partition=student-nvidia
#SBATCH --nodelist=opus3
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --nodes=1
#SBATCH --time=24:00:00
#SBATCH --nice=1000
#SBATCH --signal=B:TERM@120
#SBATCH --output=/Ziob/333490/recsys-runs/032-i2-pilot/logs/slurm-%j.out
# EXP-032 iteration 02 pilot: 8 question packs, one run directory per pack, context 4096.
# PHASE=smoke runs the first shard of every pack; PHASE=full (default) runs all shards.
# Submit again to resume: finished shards in pack-XX/out are skipped.
set -uo pipefail
export TZ=Europe/Warsaw
root=/Ziob/333490/recsys-runs/032-i2-pilot
phase=${PHASE:-full}
ctx=4096
cd "$root" || exit 1
mkdir -p logs
[[ ! -e STOP ]] || exit 0
[[ $(df -B1 --output=avail . | tail -1) -gt 5368709120 ]] || { echo "disk guard"; exit 1; }
gpus=${CUDA_VISIBLE_DEVICES:-}; [[ -n $gpus ]] || { echo "no allocated GPU"; exit 1; }
(cd input && sha256sum --quiet -c shards.sha256) || exit 1
model=/Ziob/333490/decision-bench/models/Clef-Flash-Q4_K_M.gguf
echo "eef2968c238a80d49d340430f22410ea3db9934ad1c6fdb233a503cbf9a9b54e  $model" | sha256sum -c || exit 1
runtime=/Ziob/333490/decision-bench/runtimes/llama
server=$runtime/llama-b12676/llama-server
sha256sum "$server" "$runtime"/llama-b12676/*.so* code-base/full/extract.py code-base/pilot/* > "logs/${SLURM_JOB_ID}-runtime.sha256"
export LD_LIBRARY_PATH="$runtime/llama-b12676:$runtime/cudart-llama-b12676-bin-ubuntu-cuda-12.8-x64"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_CACHE_PATH=/tmp/exp032-cuda-cache XDG_CACHE_HOME=/tmp/exp032-cache
host=$(hostname -s)

cards=()
for g in ${gpus//,/ }; do
  nvidia-smi -i "$g" --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader
  [[ $(nvidia-smi -i "$g" --query-gpu=name --format=csv,noheader) == *3080* ]] || { echo "GPU $g is not a 3080"; continue; }
  [[ $(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits) -lt 1500 ]] || { echo "GPU $g busy"; continue; }
  cards+=("$g")
done
(( ${#cards[@]} )) || { echo "no usable card"; exit 1; }

# extract <input dir> <run dir> <log name> [flags]; uses CUDA_VISIBLE_DEVICES of the caller
extract() {
  local input=$1 run=$2 name=$3; shift 3
  local t rc
  t=$(mktemp -d /tmp/jev.XXXXXXXX)
  PYTHONPATH=$run/code/src:$run/code/pilot /usr/bin/python3.12 "$run/code/full/extract.py" "$input" "$run" "$t" "$server" "$model" "$@" > "logs/$name.log" 2>&1
  rc=$?
  cp "$t/server.log" "logs/$name-server.log" 2>/dev/null || true
  rm -rf "$t"
  echo "$(date -Is) $name exit $rc"
  return $rc
}

worker() {  # <index> <gpu> <packs...>
  local i=$1 g=$2 p; shift 2
  export CUDA_VISIBLE_DEVICES=$g LLAMA_CTX=$ctx SLURM_ARRAY_TASK_ID=$((82 + i))
  export FULL_WORKER="$host-g$g-3080c$ctx-${SLURM_JOB_ID}"
  for p in "$@"; do
    [[ ! -e STOP ]] || return 0
    if [[ ! -s $p/smoke/reference/movies/answers.jsonl.gz ]]; then
      mkdir -p "pilot-$p" "$p/smoke/reference/movies"
      ln -sfn "$root/$p/code" "pilot-$p/code"
      extract "$root/input-smoke" "$root/pilot-$p" "${SLURM_JOB_ID}-g$g-$p-reference" --smoke-only || continue
      cp "pilot-$p/smoke/$FULL_WORKER/movies/answers.jsonl.gz" "$p/smoke/reference/movies/answers.jsonl.gz"
    fi
    if [[ $phase == smoke ]]; then input=$root/input-smoke; else input=$root/input; fi
    if (( $(ls -1 "$p/out" 2>/dev/null | wc -l) < $(ls -1 "$input"/reviews/*.jsonl | wc -l) )); then
      extract "$input" "$root/$p" "${SLURM_JOB_ID}-g$g-$p"
    fi
  done
}

# Both cards share each pack through claims/: one card goes up the list, the other down.
if [[ $phase == smoke ]]; then
  lists=("pack-01 pack-03 pack-05 pack-07" "pack-02 pack-04 pack-06 pack-08")
else
  lists=("pack-01 pack-02 pack-03 pack-04 pack-05 pack-06 pack-07 pack-08" "pack-08 pack-07 pack-06 pack-05 pack-04 pack-03 pack-02 pack-01")
fi
(( ${#cards[@]} == 2 )) || lists=("pack-01 pack-02 pack-03 pack-04 pack-05 pack-06 pack-07 pack-08")
pids=()
trap 'kill -TERM $(jobs -p) 2>/dev/null; pkill -TERM -P $$ 2>/dev/null; exit 143' TERM
for i in "${!lists[@]}"; do
  worker "$i" "${cards[$i]}" ${lists[$i]} &
  pids+=($!)
done
wait
for p in pack-0{1..8}; do
  echo "$p out=$(ls -1 "$p/out" 2>/dev/null | wc -l) failed=$(ls -1 "$p/failed" 2>/dev/null | wc -l)"
done
echo "done $(date -Is) phase=$phase"
