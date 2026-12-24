#!/usr/bin/env bash
# Save a fixed, low-budget progress curve, independent of the 2,000-episode benchmark.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
train="${TRAIN_ROOT:-runs/atc_b128}"
out="${1:-runs/checkpoints}"
export WORKERS="${WORKERS:-5}" EVAL_THREADS="${EVAL_THREADS:-2}"
for step in ${STEPS:-1500 5000 10000 15000 20000 25000 30000 35000 40000}; do
    label="$(printf '%06d' "$step")"
    model="$train/step_$label.pt"
    folder="$out/s$label"
    if [ ! -s "$model" ]; then echo "Pending $model"; continue; fi
    if [ ! -s "$folder/summary.json" ]; then
        echo "$(date -u) $folder"
        bash scripts/full_eval.sh "$folder" --device "${DEVICE:-cuda}" --checkpoint "$model" --crop .9 --sparse-render --episodes 5
    fi
    python - "$model" "$folder" "$step" <<'PY'
from pathlib import Path
from scripts.summarize import report
import hashlib,sys,json
import torch
m,p=map(Path,sys.argv[1:3])
r=report(p)
assert r==json.loads((p/'summary.json').read_text())
with m.open('rb') as f:
    assert r['protocol']['checkpoint_sha256']==hashlib.file_digest(f,'sha256').hexdigest()
ckpt=torch.load(m,map_location='cpu',weights_only=True)
assert ckpt['step']==int(sys.argv[3])
assert r['protocol']['crop']==.9 and r['protocol']['sparse_render'] and r['overall']['episodes']==200
assert all(t['episodes']==5 for t in r['per_task']) and len(r['per_task'])==40
print(p,'successes',r['overall']['successes'])
PY
done
