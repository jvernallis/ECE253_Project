#!/usr/bin/env bash
# Stage 3 (redesigned 2026-12-02): every experiment on our own photos, start to finish.
# Usage: caffeinate -i bash scripts/run_own_photos.sh [python] [log_dir]
# Memory-aware schedule for a 16 GB M1 (GPU memory is shared with the CPU; running NAFNet
# training next to other GPU jobs pushed the machine into heavy swap):
#   1. 5-fold CV fine-tuning, alone: NAFNet, then Zero-DCE  (resumes: finished folds are skipped)
#   2. 01 baseline (skipped if done), then 02 blur + 03 low light (2 shards each, together)
#   3. 04 composite (2 shards) as soon as blur is done, overlapping the low-light run (BM3D makes
#      low light the longest step: about 20-25 CPU-minutes per photo with all ablations)
#   4. 05 report tables (classifier-side baseline excluded) and 07 own vs ImageNet
# Nothing is tuned on our photos: parameters come from the Stage 2 chosen_params files.
set -u
PY=${1:-python}
LOG=${2:-logs/own_photos}
mkdir -p "$LOG"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_ENABLE_MPS_FALLBACK=1

sharded() {   # name script config shards
  local name=$1 script=$2 cfg=$3 n=$4 pids=() fail=0
  for ((i = 0; i < n; i++)); do
    "$PY" "experiments/$script" --config "$cfg" --mode eval --shard "$i/$n" > "$LOG/${name}_shard$i.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ $fail -eq 0 ] || { echo "$name: a shard FAILED (see $LOG)"; return 1; }
  "$PY" "experiments/$script" --config "$cfg" --merge-shards "$n" > "$LOG/${name}_merge.log" 2>&1 \
    || { echo "$name: merge FAILED"; return 1; }
  echo "$name: DONE $(date +%T)"
}

echo "start $(date +%T)"
# a NAFNet CV run started earlier may still be going: let it finish first
while pgrep -f "own_cv_finetune.py.*--model nafnet" > /dev/null; do sleep 60; done
"$PY" experiments/own_cv_finetune.py --config configs/blur_own.yaml --model nafnet --skip-existing \
    >> "$LOG/cv_nafnet.log" 2>&1 || { echo "cv nafnet FAILED"; exit 1; }
echo "cv nafnet: DONE $(date +%T)"
"$PY" experiments/own_cv_finetune.py --config configs/lowlight_own.yaml --model zerodce --skip-existing \
    >> "$LOG/cv_zerodce.log" 2>&1 || { echo "cv zerodce FAILED"; exit 1; }
echo "cv zerodce: DONE $(date +%T)"

if [ ! -f results/01_baseline_own/synthetic/per_image.csv ]; then
  "$PY" experiments/01_baseline_synthetic.py --config configs/baseline_own.yaml > "$LOG/01_baseline.log" 2>&1 \
    && echo "01 baseline: DONE $(date +%T)"
fi
( sharded 02_blur 02_blur_methods.py configs/blur_own.yaml 2; rb=$?
  sharded 04_composite 04_composite.py configs/composite_own.yaml 2; rc=$?
  exit $(( rb || rc )) ) &
BC=$!
sharded 03_lowlight 03_lowlight_methods.py configs/lowlight_own.yaml 2 &
L=$!
wait $BC; rbc=$?
wait $L; rl=$?
"$PY" experiments/05_make_report_tables.py --suffix _own --exclude-classifier-finetune --out reports/tables_own \
    > "$LOG/05_tables.log" 2>&1 && echo "05 tables: DONE"
"$PY" experiments/07_own_vs_imagenet.py > "$LOG/07_own_vs_imagenet.log" 2>&1 && echo "07 own vs imagenet: DONE"
echo "finished $(date +%T) blur+composite=$rbc lowlight=$rl"
