#!/usr/bin/env bash
# Optional parallel CPU runs. For laptops use the sequential frozen_grid.sh.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
out="${1:-runs/frozen}"
if [ "${DEVICE:-cpu}" != cpu ]; then echo "Use frozen_grid.sh sequentially on a single GPU." >&2; exit 2; fi
mkdir -p "$out"
python scripts/libero_cache.py --verify
pids=()
for pair in 'bc static' 'temporal shuffled' 'jepa jepa_res' 'jepa_ac jepa_ac_res'; do
    MODES="$pair" bash scripts/frozen_grid.sh "$out" >>"$out/lane-${pair%% *}.log" 2>&1 &
    pids+=("$!")
done
code=0
for pid in "${pids[@]}"; do wait "$pid" || code=1; done
exit "$code"
