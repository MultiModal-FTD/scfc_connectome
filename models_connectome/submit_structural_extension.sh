#!/usr/bin/env bash
set -euo pipefail
CODE=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/connectome_modelling
J1=$(sbatch --parsable "$CODE/slurm/05_structural_longitudinal.slurm")
J2=$(sbatch --parsable --dependency=afterok:$J1 "$CODE/slurm/06_regional_cascadeprep.slurm")
J3=$(sbatch --parsable --dependency=afterok:$J1 "$CODE/slurm/07_network_diagnostics.slurm")
J4=$(sbatch --parsable --dependency=afterok:$J2 "$CODE/slurm/08_cascade_model.slurm")
echo "CONNECTOME_STRUCT  : $J1"
echo "CONNECTOME_REGION  : $J2"
echo "CONNECTOME_DIAG    : $J3"
echo "CONNECTOME_CASCADE : $J4"
echo "Percolation attack models are intentionally not auto-submitted; review diagnostics first."
