#!/usr/bin/env bash
# Paired language and replanning perturbations of the public seqGRU model.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
root="${1:-runs/robust}"
export WORKERS="${WORKERS:-4}" EVAL_THREADS="${EVAL_THREADS:-2}"
for condition in reference next reverse k4 k8; do
  opts=()
  case "$condition" in
    next|reverse) opts+=(--instruction "$condition");;
    k4) opts+=(--execute 4);;
    k8) opts+=(--execute 8);;
  esac
  bash scripts/full_eval.sh "$root/$condition" --device "${DEVICE:-cuda}" --episodes 5 --crop .9 --sparse-render "${opts[@]}"
  if [ "$condition" != reference ]; then
    python scripts/compare.py "$root/reference" "$root/$condition" "$root/paired/$condition"
  fi
done
if [ -s runs/full/summary.json ]; then
  python scripts/compare.py runs/full "$root/reference" "$root/paired/render" --intersection
fi
