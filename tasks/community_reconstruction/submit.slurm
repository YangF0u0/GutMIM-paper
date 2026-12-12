#!/bin/bash
#SBATCH --job-name=gutmim_paper_task
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
: "${PAPER_PYTHON:?Select the existing research Python environment}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONDONTWRITEBYTECODE=1
for stage in prepare run summarize; do
  "$PAPER_PYTHON" -B ../../run.py "$stage" --task . "$@"
done
