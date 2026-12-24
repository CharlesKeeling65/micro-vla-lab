#!/usr/bin/env bash
# The same initial weights and training draws for each seed. Resume training atomically.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
root="${1:-runs/frozen}"
sha256sum -c references/frozen-plan.sha256
for seed in ${SEEDS:-7 19 53}; do
  for mode in ${MODES:-bc temporal jepa jepa_ac static shuffled jepa_res jepa_ac_res}; do
    out="$root/s$seed/$mode"
    mkdir -p "$out"
    echo "$(date -u) $out"
    python -u scripts/frozen.py --out "$out" --mode "$mode" --seed "$seed" --device "${DEVICE:-cpu}" \
      --threads "${THREADS:-5}" --steps "${STEPS:-12000}" --gap 8 --batch 32 >> "$out/train.log" 2>&1
    tail -1 "$out/train.log"
  done
done
