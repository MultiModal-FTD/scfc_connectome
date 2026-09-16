#!/usr/bin/env bash
#SBATCH --job-name=CONNECTOME_GAMM
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/scfc_gamm_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/scfc_gamm_%j.err

set -euo pipefail

CODE=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome
OUT=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes
PYTHON_BIN=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python

"$PYTHON_BIN" \
    "$CODE/pipeline/05_project_fixed_axes.py" \
    --config "$CODE/config.json"

module load R/4.4.3

command -v Rscript >/dev/null 2>&1 || {
    echo "ERROR: Rscript unavailable after module load R/4.4.3"
    exit 1
}

Rscript -e '
library(mgcv)
cat("mgcv OK:", as.character(packageVersion("mgcv")), "\n")
'

Rscript \
    "$CODE/pipeline/06_fit_gamm.R" \
    "$OUT/08_gamm/fixed_axis_scores_long.csv" \
    "$OUT/08_gamm/models" \
    disease_time
