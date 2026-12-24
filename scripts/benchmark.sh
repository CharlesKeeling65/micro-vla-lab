#!/usr/bin/env bash
# Run when the relevant device is idle. One process per timing configuration.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
out="${1:-runs/latency}"
checkpoint="${CHECKPOINT:-runs/atc_b128/step_001500.pt}"
args=(--n "${N:-150}" --warmup "${WARMUP:-20}" --threads "${THREADS:-8}")
for device in ${DEVICES:-cpu cuda}; do
    for name in paper seqgru big; do
        file="$out/${name}_${device}.json"
        if [ -s "$file" ]; then echo "Preserving $file"; continue; fi
        opt=()
        if [ "$name" = paper ]; then opt=(--checkpoint "$checkpoint"); fi
        if [ "$name" = big ]; then opt=(--big); fi
        echo "$file"
        python scripts/benchmark.py --device "$device" --out "$file" "${args[@]}" "${opt[@]}"
    done
    if [ "$device" = cpu ]; then
        for variant in fp32 dynamic head w8; do
            file="$out/${variant}_ort.json"
            if [ -s "$file" ]; then echo "Preserving $file"; continue; fi
            echo "$file"
            python scripts/benchmark.py --engine ort --graph "runs/edge/compare/$variant.onnx" --out "$file" "${args[@]}"
        done
    fi
done
