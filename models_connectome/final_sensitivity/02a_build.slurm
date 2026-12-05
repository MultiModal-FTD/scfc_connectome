#!/bin/bash
#SBATCH --job-name=CONN_SENS_BUILD
#SBATCH --partition=compute
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -euo pipefail

/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python \
/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/final_sensitivity/02_build_connectome_sensitivities.py
