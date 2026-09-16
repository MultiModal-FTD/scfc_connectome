#!/usr/bin/env bash
#SBATCH --job-name=CONNECTOME_PLS
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/scfc_pls_%A_%a.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/scfc_pls_%A_%a.err
set -euo pipefail
CODE=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome
PYTHON_BIN="${PYTHON_BIN:-/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python}"
ANALYSES=(baseline delta01 delta12 crosslag01_to_12)
ANALYSIS=${ANALYSES[$SLURM_ARRAY_TASK_ID]}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
"$PYTHON_BIN" "$CODE/pipeline/04_run_pls.py" --config "$CODE/config.json" --analysis "$ANALYSIS"
