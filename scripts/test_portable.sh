#!/usr/bin/env bash
# Compare graphs using identical commands, states, observation clocks and CPU policy backend.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
root="${1:-runs/edge_eval}"
graph_dir="${GRAPH_DIR:-runs/edge/compare}"
export WORKERS="${WORKERS:-4}" EVAL_THREADS="${EVAL_THREADS:-3}"
for m in ${ENGINES:-fp32 head w8 dynamic}; do
    bash scripts/full_eval.sh "$root/$m" --device cpu --onnx "$graph_dir/$m.onnx" \
        --episodes "${EPISODES:-3}" --crop .9 --sparse-render
    if [ "$m" != fp32 ]; then
        python scripts/compare.py "$root/fp32" "$root/$m" "$root/changes/$m"
    fi
done
