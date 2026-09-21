#!/bin/bash
#SBATCH --job-name=graph_topology
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/15_spatiotemporal_phenotype/connectome_metrics/logs/graph_topology_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/15_spatiotemporal_phenotype/connectome_metrics/logs/graph_topology_%j.err

set -euo pipefail

/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python \
/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/connectome_modelling/16_compute_graph_topology.py \
--manifest /network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/15_spatiotemporal_phenotype/qc/04_connectome_matrix_inventory.csv \
--pattern "atlas116_scfc_connectomes.npz" \
--nulls 100
