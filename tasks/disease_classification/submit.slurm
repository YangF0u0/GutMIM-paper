#!/bin/bash
#SBATCH --job-name=gutmim_paper_pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
: "${PAPER_PYTHON:?Select the Python environment containing gutmim}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
: "${PAPER_SEED:?Select one paper seed per Slurm task}"
"$PAPER_PYTHON" ../../run.py prepare --task . "$@"
"$PAPER_PYTHON" ../../run.py run --task . --seed "$PAPER_SEED" --label-mode "${PAPER_LABEL_MODE:-multilabel}" "$@"
