#!/usr/bin/env bash
# Counterfactual commands and replanning at the end of the local 40k budget.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
sha256sum -c references/language-40k.sha256
root=runs/student_compare
base=runs/checkpoints/s040000
model=runs/atc_b128/step_040000.pt
test -s "$base/summary.json" && test -s "$model" || { echo 'Run the 40k checkpoint check first.' >&2; exit 2; }
export WORKERS="${WORKERS:-5}" EVAL_THREADS="${EVAL_THREADS:-2}"
python scripts/order_probe.py --starts runs/big --checkpoint "$model" --out runs/analysis/order_040000
for setting in next reverse k4 k8; do
    case "$setting" in
      next|reverse) change=(--instruction "$setting");;
      k4) change=(--execute 4);;
      k8) change=(--execute 8);;
    esac
    echo "$(date -u) $setting"
    if ! test -s "$root/$setting/summary.json"; then
        bash scripts/full_eval.sh "$root/$setting" --device cuda --checkpoint "$model" \
            --episodes 5 --crop .9 --sparse-render "${change[@]}"
    fi
    python scripts/compare.py "$base" "$root/$setting" "$root/paired/$setting"
done
