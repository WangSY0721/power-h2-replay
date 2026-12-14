#!/bin/bash -l
#SBATCH --job-name=eh-patchtst
#SBATCH --partition=vip_gpu_scx7exf
#SBATCH --account=scx7exf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00
#SBATCH --output=results/train.out
#SBATCH --open-mode=append

set -euo pipefail
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the project root}}"
# Reuse the existing PowerH2Replay cluster environment.
# Environment activation scripts may read unset variables.
set +u
module load miniforge3/24.1 compilers/cuda/11.8 cudnn/8.4.0.27_cuda11.x
source activate /home/bingxing2/home/scx7exf/miniconda3/envs/torch118
set -u
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-4} / 2 ))
if (( OMP_NUM_THREADS < 1 )); then export OMP_NUM_THREADS=1; fi
export PYTHONUNBUFFERED=1
CACHE="results/prepared.npz"
if [[ -f results/campaign/COMPLETED ]]; then
    "$PYTHON" -m forecasting.extension
    exit 0
fi
if [[ ! -f "$CACHE" ]]; then
    "$PYTHON" -m forecasting.run prepare --cache "$CACHE"
fi
# Same split/seed/width/depth; multi-scale adds parameters. Report parameter counts.
for variant in single multiscale single_level; do
    prefix="results/$variant"
    if [[ -f "${prefix}_results.json" && -f "${prefix}_val_forecasts.npz" && -f "${prefix}_test_forecasts.npz" ]]; then
        echo "Reusing forecasts for $variant"
        continue
    fi
    if [[ -e "${prefix}_best.pt" || -e "${prefix}_results.json" || -e "${prefix}_val_forecasts.npz" || -e "${prefix}_test_forecasts.npz" ]]; then
        echo "Incomplete training outputs for $variant. Back up and move that variant's partial outputs before retrying." >&2
        exit 1
    fi
    case "$variant" in
        single) options=(--patch-lengths 16) ;;
        multiscale) options=(--patch-lengths 8 24) ;;
        single_level) options=(--patch-lengths 16 --level-context) ;;
    esac
    srun --ntasks=1 "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
        -m forecasting.run train --cache "$CACHE" --config configs/patchtst.json \
        --output "$prefix" "${options[@]}"
done
"$PYTHON" analyze_forecasts.py
"$PYTHON" -m forecasting.campaign
"$PYTHON" -m forecasting.extension
printf 'success\n' > results/COMPLETED
echo "Completed. Results and logs are in results/."
