#!/usr/bin/env bash
#SBATCH --job-name=REGION_FAIL
#SBATCH --partition=compute
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/REGION_FAIL_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/REGION_FAIL_%j.err

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
CODE="$BASE/code/connectome/connectome_modelling/regional_percolation_cascade"
PY="$BASE/code/envs/prevdem/bin/python"

mkdir -p "$BASE/derivatives/connectomes/logs"

cd "$CODE"

echo "===== 00 AUDIT ====="
"$PY" 00_audit_inputs.py

echo "===== 01 REGIONAL PERCOLATION IMPACT ====="
"$PY" 01_build_regional_percolation_impact.py

echo "===== 02 CASCADE + TRANSITION MERGE ====="
"$PY" 02_merge_cascade_and_transition.py

echo "===== 03 INTEGRATED GAMM ====="
module purge
module load R/4.4.3
export BASE
Rscript 03_fit_integrated_models.R "$CODE"

echo "===== 04 FINAL REGION TABLES ====="
"$PY" 04_finalize_region_tables.py

echo "===== 05 FIGURES ====="
"$PY" 05_make_figures.py

echo "===== 06 QC REPORT ====="
"$PY" 06_qc_report.py

echo "===== REGION_FAIL COMPLETE ====="
