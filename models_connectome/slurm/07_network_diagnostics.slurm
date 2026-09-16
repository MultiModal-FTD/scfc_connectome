#!/usr/bin/env bash
#SBATCH --job-name=CONNECTOME_DIAG
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/network_diag_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/network_diag_%j.err
set -euo pipefail
CODE=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/connectome_modelling
PYTHON_BIN="${PYTHON_BIN:-/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python}"
"$PYTHON_BIN" "$CODE/pipeline/12_network_diagnostics.py" --config "$CODE/config.json"
