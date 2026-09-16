#!/bin/bash
#SBATCH --job-name=POSTPROC_QC
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/qc/postproc_check/postproc_qc_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/qc/postproc_check/postproc_qc_%j.err

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
CODE="$BASE/code/connectome/connectome_modelling/qc_postproc"
OUT="$BASE/derivatives/qc/postproc_check"
PY="$BASE/code/envs/prevdem/bin/python"

mkdir -p "$OUT"

echo "===== POSTPROC QC ====="
date
hostname
echo "Python: $PY"
"$PY" --version
echo "tckmap: $(command -v tckmap || echo NOT_FOUND)"
echo

cd "$CODE"
"$PY" make_postproc_qc.py --manifest qc_review_manifest.csv --priority ALL

echo
echo "===== OUTPUT ====="
find "$OUT" -maxdepth 2 -type f | sort
