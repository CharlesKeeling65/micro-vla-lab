#!/usr/bin/env bash
# CPU software renderer. Reads the existing 25k snapshot, never modifies training.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
test -f "$__EGL_VENDOR_LIBRARY_FILENAMES"
export LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c references/closed-delay.sha256
out="${1:-runs/closed_delay}"
if [ "$#" -gt 0 ]; then shift; fi
n="${WORKERS:-7}"
mkdir -p "$out/logs"
pids=()
for ((i=0;i<n;i++)); do
    python -u scripts/closed_delay.py --workers "$n" --rank "$i" --out "$out" "$@" >>"$out/logs/$i.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [ "$status" != 0 ]; then echo "Inspect $out/logs then resume with the same command"; exit 1; fi
for mode in fresh front wrist both state all skip; do
    python scripts/summarize.py "$out/$mode"
done
