#!/usr/bin/env bash
#SBATCH --job-name=balkan-data
#SBATCH --partition=4090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
set -euo pipefail

# Slurm copies this script; use the repository directory from which it was submitted.
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the project root}"
exec bash ./generate_data.sh "$@"
