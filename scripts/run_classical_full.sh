#!/usr/bin/env bash
# Full test set, classical methods only, sharded across CPU workers.
# Usage: bash scripts/run_classical_full.sh [python] [log_dir]
#   tune (10 val scenes) -> N eval shards in parallel -> merge, for blur and low light at once.
set -u
PY=${1:-python}
LOG=${2:-logs/classical_full}
mkdir -p "$LOG"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

run() {   # name script out shards methods...
  local name=$1 script=$2 out=$3 n=$4; shift 4
  local common=(--out "$out" --methods "$@")
  "$PY" "experiments/$script" --mode tune --tune-max-scenes 10 "${common[@]}" > "$LOG/${name}_tune.log" 2>&1 \
    || { echo "$name: tune FAILED"; return 1; }
  echo "$name: tune done $(date +%T)"
  local pids=()
  for ((i = 0; i < n; i++)); do
    "$PY" "experiments/$script" --mode eval --shard "$i/$n" "${common[@]}" > "$LOG/${name}_shard$i.log" 2>&1 &
    pids+=($!)
  done
  local fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ $fail -eq 0 ] || { echo "$name: a shard FAILED (see $LOG)"; return 1; }
  echo "$name: shards done $(date +%T)"
  "$PY" "experiments/$script" --merge-shards "$n" "${common[@]}" > "$LOG/${name}_merge.log" 2>&1 \
    || { echo "$name: merge FAILED"; return 1; }
  echo "$name: DONE $(date +%T)"
}

echo "start $(date +%T)"
run blur 02_blur_methods.py results/02_blur_classical 5 \
    unsharp wiener_unmodified rl_unmodified wiener_adapted rl_adapted &
B=$!
run lowlight 03_lowlight_methods.py results/03_lowlight_classical 3 \
    histeq gamma msrcr_unmodified msrcr_adapted &
L=$!
wait $B; rb=$?
wait $L; rl=$?
echo "finished $(date +%T) blur=$rb lowlight=$rl"
