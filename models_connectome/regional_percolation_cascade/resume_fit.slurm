#!/usr/bin/env bash
#SBATCH --job-name=REGNET_FIT
#SBATCH --partition=compute
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/REGNET_FIT_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/REGNET_FIT_%j.err

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
CODE="$BASE/code/connectome/connectome_modelling/regional_percolation_cascade"
PY="$BASE/code/envs/prevdem/bin/python"

cd "$CODE"

echo "===== 02 REBUILD INTEGRATED TABLE ====="
"$PY" 02_merge_cascade_and_transition.py

echo "===== 03 INTEGRATED MODELS ====="
module purge
module load R/4.4.3
export BASE
Rscript 03_fit_integrated_models.R

echo "===== 04 FINAL REGION TABLES ====="
"$PY" 04_finalize_region_tables.py

echo "===== 05 FIGURES ====="
"$PY" 05_make_figures.py

echo "===== 06 QC REPORT ====="
"$PY" 06_qc_report.py

echo "===== REGNET_FIT COMPLETE ====="
