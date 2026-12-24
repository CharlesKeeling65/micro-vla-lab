#!/usr/bin/env bash
# One process per shard of tasks (a single GPU can be shared).
# Usage: WORKERS=7 bash scripts/full_eval.sh runs/full --device cuda
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
out="${1:-runs/full}"
if [ "$#" -gt 0 ]; then shift; fi
n="${WORKERS:-1}"
mkdir -p "$out/logs"
export OMP_NUM_THREADS="${EVAL_THREADS:-2}" MKL_NUM_THREADS="${EVAL_THREADS:-2}" OPENBLAS_NUM_THREADS=1
pids=()
for ((i=0;i<n;i++)); do
  python -u scripts/evaluate.py --suites spatial object goal ten --tasks 0 1 2 3 4 5 6 7 8 9 \
    --episodes 50 --video 0 --rank "$i" --workers "$n" --out "$out" "$@" >> "$out/logs/$i.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if [ "$rc" != 0 ]; then echo "A worker failed. Check $out/logs and resume with the same command." >&2; exit "$rc"; fi
python scripts/summarize.py "$out"

