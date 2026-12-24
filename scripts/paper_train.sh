#!/usr/bin/env bash
# Closest specified 8-query protocol, keeps the original 400k learning-rate schedule.
# Stop at a selected checkpoint with STOP_AT=N. Re-run to resume; resume state is saved atomically.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
out="${1:-runs/atc_b128}"
opts=()
if [ -s "$out/resume.pt" ]; then opts+=(--resume); fi
if [ -e "$out/config.json" ] && [ ! -e "$out/resume.pt" ]; then
  echo "No valid recovery point in $out. Use a fresh output path to preserve it." >&2
  exit 2
fi
mkdir -p "$out"
python -u scripts/train.py --mode atc --out "$out" --device cuda --steps 400000 --batch 128 --accum 1 \
  --cache-slice "${CACHE_SLICE:-32}" --checkpoint-blocks "${CHECKPOINT_BLOCKS:-0}" \
  --workers "${DATA_WORKERS:-6}" --warmup 4000 --split all \
  --lr 0.0001 --vision-lr 0.00001 --ssl-weight 0.2 --temperature 0.1 --window 8 --seed 0 \
  --log-every 100 --val-every 2500 --val-size 512 --save-every 500 --keep-every 5000 \
  --stop-at "${STOP_AT:-400000}" "${opts[@]}" 2>&1 | tee -a "$out/train.log"
