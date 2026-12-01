#!/usr/bin/env bash
#SBATCH --job-name=longsana-clean
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/longsana-clean-%j.out
#SBATCH --error=logs/longsana-clean-%j.out
set -Eeuo pipefail
cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:?Submit from this repository}}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export WORKERS=1 MAX_PROMPTS=2 SAMPLES_PER_PROMPT=1
export RUN_ROOT="${RUN_ROOT:-output/smoke/local_${SLURM_JOB_ID}}"
srun --ntasks=1 --gres=gpu:1 bash scripts/run.sh
