#!/usr/bin/env bash
# Fully CPU-based LIBERO comparison, one prefix of states per task per policy.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
test -f "$__EGL_VENDOR_LIBRARY_FILENAMES"
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c references/history-plan.sha256
out="${1:-runs/history_eval}"
train="${TRAIN_ROOT:-runs/history}"
workers="${WORKERS:-8}"
mkdir -p "$out/logs"
for seed in ${SEEDS:-7 19 53}; do
  for method in blind blind_q theia theia_q; do
    test -f "$train/s$seed/$method/summary.json" || { echo "Missing trained head $seed $method"; exit 1; }
  done
  echo "$(date -u) training seed $seed"
  pids=()
  for ((rank=0;rank<workers;rank++)); do
    python -u scripts/history_eval.py --workers "$workers" --rank "$rank" --seeds "$seed" --train "$train" --out "$out" >>"$out/logs/$rank.log" 2>&1 &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if [ "$status" != 0 ]; then echo "Inspect $out/logs then resume with the same command"; exit 1; fi
  for method in blind blind_q theia theia_q; do
    python scripts/summarize.py "$out/s$seed/$method"
  done
done
