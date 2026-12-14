#!/usr/bin/env bash
#SBATCH --job-name=eh-dispatch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=results/dispatch.out

set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the project root}}"
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
PREFIX="eval_"
variants=(single multiscale)
case "${1:-}" in
    --training-run) PREFIX=""; variants+=(single_level) ;;
    "")
        if [[ -f "results/${FORECAST_PREFIX:-}single_level_test_forecasts.npz" ]]; then
            variants+=(single_level)
        fi
        ;;
    *) echo "Usage: sbatch dispatch_cpu.sh" >&2; exit 2 ;;
esac
evaluate() {
    local label="$1" hours="$2" variant storage
    shift 2
    for variant in "${variants[@]}"; do
        for storage in 0 24 72; do
            "$PYTHON" -m forecasting.dispatch --run "results/${FORECAST_PREFIX:-}$variant" \
                --cache "${FORECAST_CACHE:-results/prepared.npz}" --storage-hours "$storage" \
                --hours "$hours" --scenarios "${N_SCENARIOS:-12}" \
                --output "results/${PREFIX}${FORECAST_PREFIX:-}${variant}${label}_storage${storage}" "$@"
        done
    done
}

if [[ -n "${EVAL_WINDOW_FILE:-}" ]]; then
    evaluated=0
    while read -r year start hours extra || [[ -n "$year" ]]; do
        [[ -z "$year" || "$year" == \#* ]] && continue
        if [[ ! "$year" =~ ^[0-9]{4}$ || ! "$start" =~ ^[0-9]+$ || ! "$hours" =~ ^[0-9]+$ || -n "$extra" ]]; then
            echo "Expected: year start_hour hours (space separated) in $EVAL_WINDOW_FILE" >&2
            exit 2
        fi
        evaluate "_${year}_start${start}_h${hours}" "$hours" --test-year "$year" --start-hour "$start"
        evaluated=1
    done < "$EVAL_WINDOW_FILE"
    if [[ "$evaluated" == 0 ]]; then
        echo "No test windows in $EVAL_WINDOW_FILE" >&2
        exit 2
    fi
else
    evaluate "" "${EVAL_HOURS:-168}"
fi
