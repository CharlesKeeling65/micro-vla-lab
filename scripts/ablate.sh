#!/usr/bin/env bash
# Matched, small-budget controls. All conditions use exactly the same sampled anchors.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
base="${1:-runs/grid}"
steps="${STEPS:-2000}"
batch="${BATCH:-8}"
seed="${SEED:-0}"
mkdir -p "$base"
for mode in bc bc_aug same simclr tcn atc; do
  out="$base/$mode"
  opts=()
  if [ -e "$out/metrics.jsonl" ] && grep -q '"complete": true' "$out/metrics.jsonl"; then
    python - "$out/config.json" "$steps" "$batch" "$seed" "$mode" <<'PY'
import json,sys
c=json.load(open(sys.argv[1]))
if (c['steps'],c['batch'],c['seed'],c['mode']) != (*map(int,sys.argv[2:5]),sys.argv[5]):
    raise ValueError('Directory contains a different run. Pick a new destination.')
PY
    continue
  fi
  if [ -e "$out/resume.pt" ]; then opts+=(--resume); fi
  python -u scripts/train.py --out "$out" --mode "$mode" --device cuda --steps "$steps" \
    --batch "$batch" --seed "$seed" --workers 3 --warmup 100 --log-every 100 --val-every 500 \
    --val-size 256 --save-every 500 "${opts[@]}" 2>&1 | tee -a "$base/$mode.log"
done
