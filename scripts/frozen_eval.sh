#!/usr/bin/env bash
# Evaluate finished frozen models. Only run one evaluation grid at a time per output root.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
root="${1:-runs/frozen_eval}"
train_root="${TRAIN_ROOT:-runs/frozen}"
export WORKERS="${WORKERS:-5}" EVAL_THREADS="${EVAL_THREADS:-2}"
for seed in ${SEEDS:-7 19 53}; do
  for mode in ${MODES:-bc temporal jepa jepa_ac static shuffled jepa_res jepa_ac_res}; do
    out="$root/s$seed/$mode"
    from="$train_root/s$seed/$mode"
    if [ ! -s "$from/summary.json" ] || [ ! -s "$from/model.pt" ]; then
      echo "Pending training $from"
      continue
    fi
    echo "$(date -u) $out"
    if [ ! -s "$out/summary.json" ]; then
      bash scripts/full_eval.sh "$out" --device "${DEVICE:-cuda}" --checkpoint "$from/model.pt" \
         --episodes 5 --crop 1 --sparse-render
    fi
    python - "$from" "$out" <<'PY'
import hashlib, json, sys
from pathlib import Path
src,out=map(Path,sys.argv[1:])
a,b=[json.loads((x/'summary.json').read_text()) for x in (src,out)]
with (src/'model.pt').open('rb') as f:
    assert b['protocol']['checkpoint_sha256']==a['model_sha256']==hashlib.file_digest(f,'sha256').hexdigest()
assert b['overall']['episodes']==200 and b['protocol']['crop']==1 and b['protocol']['sparse_render']
PY
    if [ "$mode" != bc ] && [ -s "$root/s$seed/bc/summary.json" ]; then
      python scripts/compare.py "$root/s$seed/bc" "$out" "$root/changes/s${seed}_$mode"
    fi
  done
done
