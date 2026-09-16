#!/usr/bin/env bash
#SBATCH --job-name=CONNECTOME_STRUCT
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/structural_long_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/structural_long_%j.err
set -euo pipefail
CODE=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/connectome_modelling
PYTHON_BIN="${PYTHON_BIN:-/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python}"
"$PYTHON_BIN" "$CODE/pipeline/09_build_structural_longitudinal.py" --config "$CODE/config.json"
