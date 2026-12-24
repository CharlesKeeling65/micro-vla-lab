#!/usr/bin/env bash
# Three fixed nested demonstration budgets, identical draw seeds and transforms.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
root="${1:-runs}"
sha256sum -c references/video-plan.sha256 references/video-budget-plan.sha256
base=(blind theia history)
args=()
if [ "${STAGE:-all}" = base ]; then
    args=(--modes "${base[@]}")
elif [ "${STAGE:-all}" = all ]; then
    python hardware/video_encoder.py --verify
else
    echo 'Use STAGE=all or STAGE=base' >&2
    exit 2
fi
for n in 160 16 40; do
    dir=video_b$n
    if [ "$n" -eq 160 ]; then dir=video_probe; fi
    echo "$(date -u) $dir"
    python -u hardware/video_probe.py --budget "$n" --out "$root/$dir" --threads 4 "${args[@]}"
    if [ "${STAGE:-all}" = all ]; then
        python -u scripts/video_report.py --budget "$n" --folder "$root/$dir" --out "$root/analysis/$dir"
    fi
done
if [ "${STAGE:-all}" = all ]; then
    python -u scripts/video_budget.py --root "$root" --out "$root/analysis/video_budget"
    for mode in theia history blind image224 clip224 repeat224 image384 clip384 distill shuffle; do
        python -u hardware/video_replay.py --folder "$root/video_probe/s7/$mode" \
            --episode 193 --frame 16 --report "$root/analysis/recorded/$mode.json"
    done
fi
