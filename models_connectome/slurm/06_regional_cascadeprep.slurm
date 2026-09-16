#!/usr/bin/env bash
#SBATCH --job-name=CONNECTOME_REGION
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/regional_cascadeprep_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/regional_cascadeprep_%j.err
set -euo pipefail
CODE=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/connectome_modelling
PYTHON_BIN="${PYTHON_BIN:-/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python}"
"$PYTHON_BIN" "$CODE/pipeline/10_build_regional_damage.py" --config "$CODE/config.json"
"$PYTHON_BIN" "$CODE/pipeline/11_build_cascade_exposure.py" --config "$CODE/config.json"
