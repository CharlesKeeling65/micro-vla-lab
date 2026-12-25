#!/usr/bin/env bash
# Fill in the fixed checkpoint evaluations for a standalone replication.
# Never train or write to the training directory. Existing result groups are audited again.
set -eo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -ne 2 ]; then
    echo "Usage: bash scripts/study_eval.sh RUN_ROOT THROUGH_STEP" >&2
    exit 2
fi
root="$1"
end="$2"
schedule=(1500 5000 10000 15000 20000 25000 30000 35000 40000)
chosen=()
found=no
for n in "${schedule[@]}"; do
    chosen+=("$n")
    if [[ "$n" == "$end" ]]; then found=yes; break; fi
done
if [[ "$found" != yes || -z "$root" ]]; then
    echo "Supply a run directory and one of: ${schedule[*]}" >&2
    exit 2
fi
source env.sh
export WORKERS="${WORKERS:-2}" EVAL_THREADS="${EVAL_THREADS:-2}"
if ! [[ "$WORKERS" =~ ^[1-9][0-9]*$ && "$EVAL_THREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo 'Use positive integer worker and thread counts.' >&2
    exit 2
fi
export TRAIN_ROOT="$root/atc_b128"
for n in "${chosen[@]}"; do
    printf -v tag '%06d' "$n"
    if ! test -s "$TRAIN_ROOT/step_$tag.pt"; then
        echo "Missing fixed inference file: $TRAIN_ROOT/step_$tag.pt" >&2
        exit 1
    fi
done
if [[ "$end" == 40000 ]]; then
    if ! test -s "$TRAIN_ROOT/resume_040000.pt" || ! test -s "$TRAIN_ROOT/resume_040000.json"; then
        echo 'Before a final audit, freeze a verified recovery file with scripts/preserve.py --folder RUN_ROOT/atc_b128 --step 40000 --save' >&2
        exit 1
    fi
    python scripts/preserve.py --folder "$TRAIN_ROOT" --step 40000
fi
STEPS="${chosen[*]}" DEVICE=cuda bash scripts/checkpoint_eval.sh "$root/checkpoints"
for n in "${chosen[@]}"; do
    case "$n" in
        25000) out="$root/local25";;
        35000) out="$root/local_final";;
        40000) out="$root/local40";;
        *) continue;;
    esac
    if ! test -s "$out/summary.json"; then
        printf -v tag '%06d' "$n"
        bash scripts/full_eval.sh "$out" --device cuda --checkpoint "$TRAIN_ROOT/step_$tag.pt" --crop .9 --video 1
    fi
done
python scripts/training_report.py --runs "$root" --through "$end" --student-only

