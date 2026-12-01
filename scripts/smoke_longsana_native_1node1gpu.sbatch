#!/usr/bin/env bash
#SBATCH --job-name=longsana-smoke
#SBATCH --partition=berzelius
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --account=berzelius-2026-196
#SBATCH --output=logs/longsana-smoke-%j.out
#SBATCH --error=logs/longsana-smoke-%j.out
set -Eeuo pipefail
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit from this repository}}"
module load buildenv-gcccuda/12.1.1-gcc12.3.0
export WORKERS=1 MAX_PROMPTS="${MAX_PROMPTS:-2}" SAMPLES_PER_PROMPT=1
export RUN_ROOT="${RUN_ROOT:-output/smoke/${SLURM_JOB_ID}}"
srun --ntasks=1 --gres=gpu:1 bash scripts/run.sh
