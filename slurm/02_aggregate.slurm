#!/usr/bin/env bash
#SBATCH --job-name=CONNECTOME_AGG
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/scfc_aggregate_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/scfc_aggregate_%j.err
set -euo pipefail
CODE=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome
PYTHON_BIN="${PYTHON_BIN:-/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python}"
"$PYTHON_BIN" "$CODE/pipeline/02_aggregate_longitudinal.py" --config "$CODE/config.json"
"$PYTHON_BIN" "$CODE/pipeline/03_make_reliability_mask.py" --config "$CODE/config.json"
