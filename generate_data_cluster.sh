#!/usr/bin/env bash
#SBATCH --job-name=balkan-data
#SBATCH --partition=4090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Aufruf aus dem Projektordner:
#   mkdir -p logs
#   VENV=~/venv sbatch generate_data_cluster.sh -training_data 20000 -test_data 1000
set -euo pipefail

# Slurm copies this script; use the repository directory from which it was submitted.
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the project root}"
if [ -n "${VENV:-}" ]; then
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
fi
exec bash ./generate_data.sh "$@"
