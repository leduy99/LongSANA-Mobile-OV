#!/usr/bin/env bash
#SBATCH --job-name=longsana-vbench
#SBATCH --partition=berzelius
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --time=72:00:00
#SBATCH --account=berzelius-2026-196
#SBATCH --output=logs/longsana-vbench-%j.out
#SBATCH --error=logs/longsana-vbench-%j.out
set -Eeuo pipefail
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit from this repository}}"
module load buildenv-gcccuda/12.1.1-gcc12.3.0
export WORKERS=8
srun --ntasks=1 --gres=gpu:8 bash scripts/run.sh
