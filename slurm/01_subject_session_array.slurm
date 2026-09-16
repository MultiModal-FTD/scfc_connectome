#!/usr/bin/env bash
#SBATCH --job-name=CONNECTOME
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/scfc_subses_%A_%a.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/scfc_subses_%A_%a.err
set -euo pipefail
CODE=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome
CONFIG="$CODE/config.json"
PYTHON_BIN="${PYTHON_BIN:-/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
"$PYTHON_BIN" "$CODE/pipeline/01_prepare_subject_session.py" --config "$CONFIG" --index "$SLURM_ARRAY_TASK_ID"
