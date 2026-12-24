#!/usr/bin/env bash
# Four interventions and a repeated nominal branch. Inference uses CPU, rendering uses EGL.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
sha256sum -c references/branch-plan.sha256
out="${1:-runs/branches}"
workers="${WORKERS:-3}"
mkdir -p "$out/logs"
export OMP_NUM_THREADS="${EVAL_THREADS:-2}" MKL_NUM_THREADS="${EVAL_THREADS:-2}"
pids=()
for ((i=0;i<workers;i++)); do
  python -u scripts/branches.py --threads "$OMP_NUM_THREADS" --workers "$workers" \
    --rank "$i" --limit "${LIMIT:-0}" --out "$out" >> "$out/logs/$i.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if [ "$rc" != 0 ]; then echo "See $out/logs for branch failures" >&2; exit "$rc"; fi
echo "Branch observations in $out"
