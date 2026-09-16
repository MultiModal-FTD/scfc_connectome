#!/usr/bin/env bash
#SBATCH --job-name=CONNECTOME_CASCADE
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/cascade_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/cascade_%j.err
set -euo pipefail
CODE=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/connectome_modelling
OUT=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes
module load R/4.4.3
Rscript "$CODE/pipeline/14_fit_cascade.R" "$OUT/11_cascade/cascade_exposure_long.csv" "$OUT/11_cascade/models"
