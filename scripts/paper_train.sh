#!/usr/bin/env bash
# Independent 8-query ATC implementation.
# The classroom run defaults to 40k, keeping the original 400k learning-rate schedule.
# STOP_AT is the cumulative, positive update limit. Re-run to load resume.pt.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
out="${1:-runs/atc_b128}"
stop="${STOP_AT:-40000}"
if ! [[ "$stop" =~ ^[1-9][0-9]*$ ]]; then
  echo "STOP_AT must be a positive cumulative step count." >&2
  exit 2
fi
opts=()
if [ -s "$out/resume.pt" ]; then opts+=(--resume); fi
if [ -e "$out/config.json" ] && [ ! -e "$out/resume.pt" ]; then
  echo "No valid recovery point in $out. Use a fresh output path to preserve it." >&2
  exit 2
fi
mkdir -p "$out"
# Read the whole pipeline and exit as one Bash command before starting the long job.
{
  python -u scripts/train.py --mode atc --out "$out" --device cuda --steps 400000 --batch 128 --accum 1 \
    --cache-slice "${CACHE_SLICE:-32}" --checkpoint-blocks "${CHECKPOINT_BLOCKS:-0}" \
    --workers "${DATA_WORKERS:-6}" --warmup 4000 --split all \
    --lr 0.0001 --vision-lr 0.00001 --ssl-weight 0.2 --temperature 0.1 --window 8 --seed 0 \
    --log-every 100 --val-every 2500 --val-size 512 --save-every 500 --keep-every 5000 --keep-at 1500 \
    --stop-at "$stop" "${opts[@]}" 2>&1 | tee -a "$out/train.log"
  exit "$?"
}
