#!/usr/bin/env bash
# Extend only the three primary methods. One grid at a time per GPU.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
sha256sum -c references/extended-plan.sha256
root="${1:-runs/frozen_extended}"
train="${TRAIN_ROOT:-runs/frozen}"
original="${ORIGINAL_ROOT:-runs/frozen_eval}"
export WORKERS="${WORKERS:-5}" EVAL_THREADS="${EVAL_THREADS:-2}"
for seed in ${SEEDS:-7 19 53}; do
    for mode in ${MODES:-bc temporal jepa}; do
        out="$root/s$seed/$mode"
        ckpt="$train/s$seed/$mode/model.pt"
        echo "$(date -u) $out"
        python scripts/extended.py --root "$root" --train "$train" --original "$original" --prepare "$seed" "$mode"
        if [ ! -s "$out/summary.json" ]; then
            bash scripts/full_eval.sh "$out" --device cuda --checkpoint "$ckpt" --crop 1 \
                 --offset 5 --episodes 45 --sparse-render
        fi
        python scripts/summarize.py "$out" --check-full --peek
    done
done
