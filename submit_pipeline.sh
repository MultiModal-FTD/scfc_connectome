#!/usr/bin/env bash
set -euo pipefail

CODE=/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome
OUT=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes
CONFIG="$CODE/config.json"

PYTHON_BIN="${PYTHON_BIN:-/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python}"

mkdir -p "$OUT/logs"
cd "$CODE"

"$PYTHON_BIN" pipeline/00_build_manifest.py \
    --config "$CONFIG"

MANIFEST="$OUT/00_manifest/subject_session_manifest.csv"

read -r N_ELIGIBLE ARRAY_SPEC <<< "$(
"$PYTHON_BIN" - <<PY
import pandas as pd

d = pd.read_csv("$MANIFEST")

# Process every structurally valid subject/session.
# Functional absence/QC failure is handled inside the subject-session
# preparation stage and represented as FC=NaN.
ok = d["required_structural_present"].astype(bool)

idx = d.loc[ok, "array_index"].astype(int).tolist()

print(
    len(idx),
    ",".join(map(str, idx))
)
PY
)"

if [[ "$N_ELIGIBLE" -lt 1 || -z "$ARRAY_SPEC" ]]; then
    echo "ERROR: zero matched SC+FC subject/session rows."
    exit 1
fi

echo "Structurally eligible subject-sessions: $N_ELIGIBLE"

J1=$(sbatch \
    --parsable \
    --array="${ARRAY_SPEC}%30" \
    slurm/01_subject_session_array.slurm)

echo "Subject/session array: $J1"

J2=$(sbatch \
    --parsable \
    --dependency=afterok:$J1 \
    slurm/02_aggregate.slurm)

echo "Aggregation/reliability: $J2"

J3=$(sbatch \
    --parsable \
    --dependency=afterok:$J2 \
    --array=0-3 \
    slurm/03_pls_array.slurm)

echo "PLS array: $J3"

J4=$(sbatch \
    --parsable \
    --dependency=afterok:$J3 \
    slurm/04_project_gamm.slurm)

echo "Fixed-axis/GAMM: $J4"
echo
echo "FINAL PIPELINE JOB: $J4"
