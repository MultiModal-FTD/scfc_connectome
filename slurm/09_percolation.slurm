#!/usr/bin/env bash
#SBATCH --job-name=percolation
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/percolation_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/percolation_%j.err

set -euo pipefail

CODE=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome
PYTHON_BIN="${PYTHON_BIN:-/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python}"

mkdir -p /network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs

"$PYTHON_BIN" - <<'PY'
import numpy, pandas, scipy
print('Python dependencies OK')
print('numpy', numpy.__version__)
print('pandas', pandas.__version__)
print('scipy', scipy.__version__)
PY

"$PYTHON_BIN" "$CODE/pipeline/13_run_percolation.py" \
  --config "$CODE/config.json" \
  --densities 0.10,0.20,0.30 \
  --primary-density 0.20 \
  --random-permutations 100 \
  --seed 20260916
