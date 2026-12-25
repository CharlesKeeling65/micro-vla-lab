#!/usr/bin/env bash
# Read the specific 8-query snapshots; never update the training directory.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
sha256sum -c references/edge-40k.sha256
step="${STEP:-40000}"
case "$step" in 10000|35000|40000) ;; *) echo "Choose STEP=10000, 35000 or 40000" >&2; exit 2;; esac
tag="$(printf '%06d' "$step")"
model="runs/atc_b128/step_$tag.pt"
graph="runs/edge/paper_$tag"
timings="runs/timing_$tag"
bench="runs/edge_eval_$tag"
test -s "$model"

function audit_export_files() {
    if ! test -s "$graph/audit.json"; then
        local flag=()
        if test -s "$graph/card.json"; then flag=(--audit-only); fi
        python -u scripts/export_edge.py --checkpoint "$model" --out "$graph" --threads 3 "${flag[@]}"
    fi
    local mode=()
    if test -s "hardware/portable/paper8-$tag-cpu.zip"; then mode=(--check); fi
    python scripts/paper_bundle.py --step "$step" "${mode[@]}"
}
function measure_one_runtime() {
    local name="$1"
    shift
    if ! test -s "$timings/$name.json"; then
        python scripts/benchmark.py --threads 8 --warmup 20 --n 150 --out "$timings/$name.json" "$@"
    fi
}

case "${1:-export}" in
    export) audit_export_files ;;
    rollouts)
        test -s "$graph/audit.json"
        test "$step" = 40000
        export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
        test -f "$__EGL_VENDOR_LIBRARY_FILENAMES"
        export LP_NUM_THREADS=1 GRAPH_DIR="$graph" EPISODES=5 WORKERS="${WORKERS:-8}" EVAL_THREADS=2
        export ENGINES="fp32 head w8 dynamic"
        bash scripts/test_portable.sh "$bench"
        ;;
    compare-cpu)
        test "$step" = 40000
        sha256sum -c references/backend-40k.sha256
        test -s "$bench/fp32/summary.json" && test -s "runs/checkpoints/s$tag/summary.json" || {
            echo 'Run the 40k sparse check and the ONNX rollouts first.' >&2
            exit 2
        }
        if ! test -s "$bench/torch_cpu/summary.json"; then
            export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
            test -f "$__EGL_VENDOR_LIBRARY_FILENAMES"
            export LP_NUM_THREADS=1 WORKERS="${WORKERS:-7}" EVAL_THREADS=2
            bash scripts/full_eval.sh "$bench/torch_cpu" --device cpu --checkpoint "$model" \
                --episodes 5 --crop .9 --sparse-render
        fi
        python scripts/compare.py "runs/checkpoints/s$tag" "$bench/fp32" runs/analysis/native40_vs_ort
        python scripts/compare.py "$bench/torch_cpu" "$bench/fp32" runs/analysis/cpu40_vs_ort
        ;;
    timing-cpu)
        test -s "$graph/card.json"
        measure_one_runtime paper_cpu --device cpu --checkpoint "$model"
        for name in fp32 head w8 dynamic; do
            measure_one_runtime "$name" --device cpu --engine ort --graph "$graph/$name.onnx"
        done
        ;;
    timing-cuda)
        measure_one_runtime paper_cuda --device cuda --checkpoint "$model"
        ;;
    *) echo "Usage: STEP=40000 bash scripts/edge_checks.sh [export|rollouts|compare-cpu|timing-cpu|timing-cuda]" >&2; exit 2;;
esac
