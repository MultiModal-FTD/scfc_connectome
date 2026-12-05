#!/bin/bash
set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
PY="$BASE/code/envs/prevdem/bin/python"

ROOT="$BASE/derivatives/connectomes/15_spatiotemporal_phenotype"
MM="$ROOT/multimodal"

CODE="$BASE/code/connectome/final_sensitivity"
SENS="$BASE/derivatives/connectomes/final_sensitivity"
LOG="$SENS/logs"

MODEL_SRC="$BASE/code/connectome/connectome_modelling/19_model_regional_trajectories.py"

ARRAYS="$MM/37_multimodal_edge_arrays.npz"
PRIMARY_REGIONAL="$MM/37c_regional_multimodal_long.csv"
PRIMARY_MODEL="$ROOT/models/38_regional_multimodal_group_time.csv"
STATIC="$ROOT/inputs/02_subject_static.csv"

mkdir -p \
  "$CODE" \
  "$SENS/inputs" \
  "$SENS/visit_specific_scfc/models" \
  "$SENS/visit_specific_scfc/spatial_vectors" \
  "$SENS/visit_specific_scfc/qc" \
  "$SENS/raw_strength/models" \
  "$SENS/raw_strength/spatial_vectors" \
  "$SENS/raw_strength/qc" \
  "$SENS/comparison" \
  "$SENS/paper_ready" \
  "$LOG"

echo "======================================================================"
echo "1. PREFLIGHT — FROZEN PRIMARY FILES"
echo "======================================================================"

for F in \
  "$ARRAYS" \
  "$PRIMARY_REGIONAL" \
  "$PRIMARY_MODEL" \
  "$STATIC" \
  "$MODEL_SRC"
do
    [[ -s "$F" ]] || {
        echo "STOP — missing required primary file:"
        echo "$F"
        exit 1
    }
    echo "PRESENT: $F"
done

if [[ -s "$SENS/FINAL_CONNECTOME_SENSITIVITY_COMPLETE" ]]; then
    echo
    echo "STOP — final connectome sensitivity marker already exists."
    cat "$SENS/FINAL_CONNECTOME_SENSITIVITY_COMPLETE"
    exit 2
fi

EXISTING=$(
    squeue -u "$USER" -h -o "%i %j %T" \
    | grep -E 'CONN_SENS_' \
    || true
)

if [[ -n "$EXISTING" ]]; then
    echo "$EXISTING"
    echo "STOP — connectome sensitivity jobs already exist."
    exit 3
fi

echo "PASS — primary frozen inputs present."
echo "PASS — no duplicate sensitivity jobs."

echo
echo "======================================================================"
echo "2. CREATE STEP 2 INPUT BUILDER"
echo "======================================================================"

cat > "$CODE/02_build_connectome_sensitivities.py" <<'PYEOF'
#!/usr/bin/env python3

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

ROOT = (
    BASE
    / "derivatives/connectomes/15_spatiotemporal_phenotype"
)

MM = ROOT / "multimodal"

SENS = (
    BASE
    / "derivatives/connectomes/final_sensitivity"
)

OUT = SENS / "inputs"
OUT.mkdir(parents=True, exist_ok=True)

ARRAYS = MM / "37_multimodal_edge_arrays.npz"
REGIONAL = MM / "37c_regional_multimodal_long.csv"

NROI = 116
MIN_REGIONAL_EDGES = 10
MIN_GLOBAL_EDGES = 100


def canon(x):
    if isinstance(x, bytes):
        x = x.decode()

    x = str(x).strip().upper()

    x = re.sub(
        r"^SUB[-_]?",
        "",
        x
    )

    return re.sub(
        r"[^A-Z0-9]",
        "",
        x
    )


def fisher_z(r):
    if not np.isfinite(r):
        return np.nan

    return np.arctanh(
        np.clip(
            r,
            -0.999999,
            0.999999
        )
    )


z = np.load(
    ARRAYS,
    allow_pickle=True
)

required = [
    "sc_log1p",
    "fc_z",
    "subjects",
    "visits",
    "edge_i",
    "edge_j",
]

missing = [
    x for x in required
    if x not in z.files
]

if missing:
    raise RuntimeError(
        f"Missing arrays: {missing}"
    )

sc = np.asarray(
    z["sc_log1p"],
    dtype=float
)

fc = np.asarray(
    z["fc_z"],
    dtype=float
)

subjects = [
    canon(x)
    for x in z["subjects"]
]

visits = [
    str(
        x.decode()
        if isinstance(x, bytes)
        else x
    )
    for x in z["visits"]
]

ii = np.asarray(
    z["edge_i"],
    dtype=int
)

jj = np.asarray(
    z["edge_j"],
    dtype=int
)

if sc.shape != (68, 3, 6670):
    raise RuntimeError(
        f"Unexpected SC shape: {sc.shape}"
    )

if fc.shape != (68, 3, 6670):
    raise RuntimeError(
        f"Unexpected FC shape: {fc.shape}"
    )

if visits != [
    "M000",
    "M016",
    "M032"
]:
    raise RuntimeError(
        f"Unexpected visits: {visits}"
    )

regional = pd.read_csv(
    REGIONAL
)

if len(regional) != 68 * 3 * 116:
    raise RuntimeError(
        f"Unexpected regional rows: {len(regional)}"
    )

regional["_canon_subject"] = (
    regional["subject_key"]
    .map(canon)
)

group_lookup = (
    regional[
        ["_canon_subject", "group"]
    ]
    .drop_duplicates()
    .set_index("_canon_subject")
    ["group"]
    .to_dict()
)

scfc_values = {}
raw_strength_values = {}
global_rows = []

for si, sid in enumerate(subjects):

    if sid not in group_lookup:
        raise RuntimeError(
            f"Subject absent from regional table: {sid}"
        )

    group = group_lookup[sid]

    for vi, visit in enumerate(visits):

        avec = sc[si, vi]
        fvec = fc[si, vi]

        A = np.zeros(
            (NROI, NROI),
            dtype=float
        )

        A[ii, jj] = avec
        A[jj, ii] = avec

        F = np.full(
            (NROI, NROI),
            np.nan,
            dtype=float
        )

        F[ii, jj] = fvec
        F[jj, ii] = fvec

        np.fill_diagonal(
            A,
            0.0
        )

        np.fill_diagonal(
            F,
            np.nan
        )

        if np.any(A < -1e-12):
            raise RuntimeError(
                f"Negative log-SC: {sid}/{visit}"
            )

        # Exact inversion of the frozen log1p(SIFT2)
        raw = np.expm1(A)

        if not np.isfinite(raw).all():
            raise RuntimeError(
                f"Non-finite raw SIFT2 reconstruction: "
                f"{sid}/{visit}"
            )

        raw_strength = np.sum(
            raw,
            axis=1
        )

        current_mask = (
            np.isfinite(A)
            & (A > 0)
        )

        np.fill_diagonal(
            current_mask,
            False
        )

        # --------------------------------------------------
        # Visit-specific regional SC-FC neighbourhood
        # --------------------------------------------------

        for ridx in range(NROI):

            valid = (
                current_mask[ridx]
                & np.isfinite(A[ridx])
                & np.isfinite(F[ridx])
            )

            n = int(
                valid.sum()
            )

            rho = np.nan
            zz = np.nan

            if n >= MIN_REGIONAL_EDGES:

                x = A[
                    ridx,
                    valid
                ]

                y = F[
                    ridx,
                    valid
                ]

                if (
                    np.unique(x).size >= 3
                    and
                    np.unique(y).size >= 3
                ):

                    rho, _ = spearmanr(
                        x,
                        y
                    )

                    if np.isfinite(rho):
                        zz = fisher_z(rho)

            key = (
                sid,
                visit,
                ridx + 1
            )

            scfc_values[key] = {
                "rho": rho,
                "z": zz,
                "n": n,
                "neighborhood_n":
                    int(
                        current_mask[
                            ridx
                        ].sum()
                    ),
            }

            raw_strength_values[key] = (
                raw_strength[ridx]
            )

        # --------------------------------------------------
        # Visit-specific global coupling
        # --------------------------------------------------

        mask_u = current_mask[
            ii,
            jj
        ]

        valid = (
            mask_u
            & np.isfinite(avec)
            & np.isfinite(fvec)
        )

        n = int(
            valid.sum()
        )

        rho = np.nan
        zz = np.nan

        if n >= MIN_GLOBAL_EDGES:

            x = avec[valid]
            y = fvec[valid]

            if (
                np.unique(x).size >= 3
                and
                np.unique(y).size >= 3
            ):

                rho, _ = spearmanr(
                    x,
                    y
                )

                if np.isfinite(rho):
                    zz = fisher_z(rho)

        global_rows.append({
            "subject_key": sid,
            "group": group,
            "visit": visit,
            "scfc_coupling_rho":
                rho,
            "scfc_coupling_z":
                zz,
            "scfc_n_edges":
                n,
            "scfc_visit_neighborhood_edges":
                int(mask_u.sum()),
        })


# ----------------------------------------------------------
# Visit-specific SC-FC regional sensitivity table
# ----------------------------------------------------------

visit_df = regional.copy()

new_rho = []
new_z = []
new_n = []
new_neigh = []

for _, r in visit_df.iterrows():

    key = (
        canon(r["subject_key"]),
        str(r["visit"]),
        int(r["region_id"]),
    )

    if key not in scfc_values:
        raise RuntimeError(
            f"Missing visit-specific key: {key}"
        )

    v = scfc_values[key]

    new_rho.append(
        v["rho"]
    )

    new_z.append(
        v["z"]
    )

    new_n.append(
        v["n"]
    )

    new_neigh.append(
        v["neighborhood_n"]
    )

visit_df[
    "scfc_coupling_rho"
] = new_rho

visit_df[
    "scfc_coupling_z"
] = new_z

visit_df[
    "scfc_n_edges"
] = new_n

visit_df[
    "scfc_baseline_edges"
] = new_neigh

visit_df[
    "sensitivity_definition"
] = (
    "visit_specific_SC_gt_0_neighborhood"
)

visit_df = visit_df.drop(
    columns=["_canon_subject"]
)

visit_out = (
    OUT
    / "02_visit_specific_scfc_regional.csv"
)

visit_df.to_csv(
    visit_out,
    index=False
)


# ----------------------------------------------------------
# Raw SIFT2 regional-strength sensitivity table
# ----------------------------------------------------------

raw_df = regional.copy()

vals = []

for _, r in raw_df.iterrows():

    key = (
        canon(r["subject_key"]),
        str(r["visit"]),
        int(r["region_id"]),
    )

    if key not in raw_strength_values:
        raise RuntimeError(
            f"Missing raw-strength key: {key}"
        )

    vals.append(
        raw_strength_values[key]
    )

raw_df[
    "sc_strength_raw"
] = vals

raw_df[
    "sensitivity_definition"
] = (
    "raw_SIFT2_regional_strength"
)

raw_df = raw_df.drop(
    columns=["_canon_subject"]
)

raw_out = (
    OUT
    / "03_raw_sift2_strength_regional.csv"
)

raw_df.to_csv(
    raw_out,
    index=False
)


# ----------------------------------------------------------
# Global visit-specific table
# ----------------------------------------------------------

global_df = pd.DataFrame(
    global_rows
)

global_out = (
    OUT
    / "02b_visit_specific_scfc_global.csv"
)

global_df.to_csv(
    global_out,
    index=False
)


# ----------------------------------------------------------
# QC
# ----------------------------------------------------------

qc = {
    "status":
        "PASS_CONNECTOME_SENSITIVITY_INPUTS",

    "subjects":
        len(subjects),

    "visits":
        visits,

    "regions":
        NROI,

    "regional_rows":
        len(visit_df),

    "visit_specific_scfc_finite":
        int(
            np.isfinite(
                visit_df[
                    "scfc_coupling_z"
                ]
            ).sum()
        ),

    "raw_strength_finite":
        int(
            np.isfinite(
                raw_df[
                    "sc_strength_raw"
                ]
            ).sum()
        ),

    "definitions": {
        "primary_scfc":
            (
                "fixed M000 SC>0 neighborhood; "
                "Spearman log1p(SIFT2) vs FCz"
            ),

        "sensitivity_scfc":
            (
                "visit-specific SC>0 neighborhood; "
                "Spearman log1p(SIFT2) vs FCz"
            ),

        "primary_strength":
            "sum log1p(SIFT2)",

        "sensitivity_strength":
            "sum raw SIFT2",
    }
}

(
    OUT
    / "02_connectome_sensitivity_input_QC.json"
).write_text(
    json.dumps(
        qc,
        indent=2
    )
    + "\n"
)

print(
    json.dumps(
        qc,
        indent=2
    )
)

print()
print(
    "PASS — Step 2 sensitivity inputs built."
)
PYEOF

chmod 750 \
  "$CODE/02_build_connectome_sensitivities.py"

echo "Created input builder."

echo
echo "======================================================================"
echo "3. CLONE EXACT PRIMARY MIXED MODEL FOR EACH SENSITIVITY"
echo "======================================================================"

"$PY" - \
  "$MODEL_SRC" \
  "$SENS" \
  "$ROOT" \
  "$CODE" <<'PYEOF'

from pathlib import Path
import re
import sys

SRC = Path(sys.argv[1])
SENS = Path(sys.argv[2])
ROOT = Path(sys.argv[3])
CODE = Path(sys.argv[4])

src = SRC.read_text()

required = [
    'REGIONAL_FILE = MM / "37c_regional_multimodal_long.csv"',
    'STATIC_FILE = ROOT / "inputs/02_subject_static.csv"',
    'MODELS = ROOT / "models"',
    'SPATIAL = ROOT / "spatial_vectors"',
    'QC = ROOT / "qc"',
]

for x in required:
    if x not in src:
        raise RuntimeError(
            f"Primary model contract changed: {x}"
        )


def make_variant(
    output_file,
    regional_file,
    base_dir,
    outcome
):

    txt = src

    txt = txt.replace(
        'REGIONAL_FILE = MM / "37c_regional_multimodal_long.csv"',
        (
            'REGIONAL_FILE = Path('
            + repr(str(regional_file))
            + ')'
        )
    )

    txt = txt.replace(
        'STATIC_FILE = ROOT / "inputs/02_subject_static.csv"',
        (
            'STATIC_FILE = Path('
            + repr(
                str(
                    ROOT
                    / "inputs/02_subject_static.csv"
                )
            )
            + ')'
        )
    )

    txt = txt.replace(
        'MODELS = ROOT / "models"',
        (
            'MODELS = Path('
            + repr(
                str(
                    base_dir
                    / "models"
                )
            )
            + ')'
        )
    )

    txt = txt.replace(
        'SPATIAL = ROOT / "spatial_vectors"',
        (
            'SPATIAL = Path('
            + repr(
                str(
                    base_dir
                    / "spatial_vectors"
                )
            )
            + ')'
        )
    )

    txt = txt.replace(
        'QC = ROOT / "qc"',
        (
            'QC = Path('
            + repr(
                str(
                    base_dir
                    / "qc"
                )
            )
            + ')'
        )
    )

    pattern = (
        r'OUTCOMES = \[\n'
        r'(?:.*\n)*?'
        r'\]\n\nCONTRASTS ='
    )

    replacement = (
        'OUTCOMES = [\n'
        f'    "{outcome}",\n'
        ']\n\nCONTRASTS ='
    )

    txt2, n = re.subn(
        pattern,
        replacement,
        txt,
        count=1
    )

    if n != 1:
        raise RuntimeError(
            "Could not patch OUTCOMES block."
        )

    output_file.write_text(
        txt2
    )


make_variant(
    CODE
    / "02_model_visit_specific_scfc.py",

    SENS
    / "inputs/02_visit_specific_scfc_regional.csv",

    SENS
    / "visit_specific_scfc",

    "scfc_coupling_z",
)

make_variant(
    CODE
    / "02_model_raw_strength.py",

    SENS
    / "inputs/03_raw_sift2_strength_regional.csv",

    SENS
    / "raw_strength",

    "sc_strength_raw",
)

print(
    "PASS — exact primary model cloned "
    "for both sensitivities."
)
PYEOF

chmod 750 \
  "$CODE/02_model_visit_specific_scfc.py" \
  "$CODE/02_model_raw_strength.py"

echo
echo "======================================================================"
echo "4. CREATE COMPARATOR — STEP 2 FINAL RESULTS"
echo "======================================================================"

cat > "$CODE/02_compare_connectome_sensitivities.py" <<'PYEOF'
#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import (
    pearsonr,
    spearmanr,
)

BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

ROOT = (
    BASE
    / "derivatives/connectomes/15_spatiotemporal_phenotype"
)

SENS = (
    BASE
    / "derivatives/connectomes/final_sensitivity"
)

OUT = SENS / "comparison"
OUT.mkdir(
    parents=True,
    exist_ok=True
)

PRIMARY = (
    ROOT
    / "models/38_regional_multimodal_group_time.csv"
)

SCFC = (
    SENS
    / "visit_specific_scfc/models/"
      "38_regional_multimodal_group_time.csv"
)

RAW = (
    SENS
    / "raw_strength/models/"
      "38_regional_multimodal_group_time.csv"
)

p = pd.read_csv(PRIMARY)
s = pd.read_csv(SCFC)
r = pd.read_csv(RAW)

primary_scfc = p[
    p["outcome"]
    == "scfc_coupling_z"
].copy()

primary_strength = p[
    p["outcome"]
    == "sc_strength_log"
].copy()

alt_scfc = s[
    s["outcome"]
    == "scfc_coupling_z"
].copy()

alt_strength = r[
    r["outcome"]
    == "sc_strength_raw"
].copy()

keys = [
    "contrast",
    "region_id",
]

rows = []


def bool_series(x):
    if x.dtype == bool:
        return x

    return (
        x.astype(str)
        .str.lower()
        .isin([
            "true",
            "1",
            "yes",
        ])
    )


def compare(
    family,
    primary,
    alternative
):

    a = primary.merge(
        alternative,
        on=keys,
        how="inner",
        suffixes=(
            "_primary",
            "_alternative",
        ),
        validate="one_to_one",
    )

    if len(a) != 116 * 6:
        raise RuntimeError(
            f"{family}: unexpected merged rows "
            f"{len(a)}"
        )

    for contrast in (
        list(
            sorted(
                a["contrast"].unique()
            )
        )
        + ["ALL"]
    ):

        if contrast == "ALL":
            d = a.copy()
        else:
            d = a[
                a["contrast"]
                == contrast
            ].copy()

        x = pd.to_numeric(
            d[
                "estimate_HC_M000_SD_primary"
            ],
            errors="coerce",
        ).to_numpy(float)

        y = pd.to_numeric(
            d[
                "estimate_HC_M000_SD_alternative"
            ],
            errors="coerce",
        ).to_numpy(float)

        valid = (
            np.isfinite(x)
            & np.isfinite(y)
        )

        xv = x[valid]
        yv = y[valid]

        if len(xv) < 3:
            pr = np.nan
            sr = np.nan
        else:
            pr = pearsonr(
                xv,
                yv
            ).statistic

            sr = spearmanr(
                xv,
                yv
            ).statistic

        sign = (
            float(
                np.mean(
                    np.sign(xv)
                    == np.sign(yv)
                )
            )
            if len(xv)
            else np.nan
        )

        p_sig = bool_series(
            d.loc[
                valid,
                "fdr_significant_primary"
            ]
        ).to_numpy()

        a_sig = bool_series(
            d.loc[
                valid,
                "fdr_significant_alternative"
            ]
        ).to_numpy()

        sig_agree = (
            float(
                np.mean(
                    p_sig
                    == a_sig
                )
            )
            if len(p_sig)
            else np.nan
        )

        # Top-20 overlap by absolute standardized effect.
        if len(xv) >= 20:

            order_x = np.argsort(
                np.abs(xv)
            )[-20:]

            order_y = np.argsort(
                np.abs(yv)
            )[-20:]

            overlap = (
                len(
                    set(order_x)
                    & set(order_y)
                )
                / 20
            )

        else:
            overlap = np.nan

        rows.append({
            "analysis_family":
                family,

            "contrast":
                contrast,

            "n_pairs":
                int(valid.sum()),

            "pearson_standardized_beta":
                pr,

            "spearman_standardized_beta":
                sr,

            "sign_agreement":
                sign,

            "fdr_significance_agreement":
                sig_agree,

            "top20_abs_effect_overlap":
                overlap,

            "n_primary_fdr_significant":
                int(
                    p_sig.sum()
                ),

            "n_alternative_fdr_significant":
                int(
                    a_sig.sum()
                ),
        })


compare(
    "SCFC_fixed_M000_vs_visit_specific_neighborhood",
    primary_scfc,
    alt_scfc,
)

compare(
    "regional_strength_log1p_SIFT2_vs_raw_SIFT2",
    primary_strength,
    alt_strength,
)

out = pd.DataFrame(
    rows
)

out.to_csv(
    OUT
    / "04_connectome_sensitivity_concordance.csv",
    index=False
)

all_rows = out[
    out["contrast"]
    == "ALL"
].copy()

report = {
    "status":
        "PASS_CONNECTOME_FINAL_SENSITIVITY",

    "analyses": {
        row[
            "analysis_family"
        ]: {
            "n_pairs":
                int(
                    row["n_pairs"]
                ),

            "pearson":
                float(
                    row[
                        "pearson_standardized_beta"
                    ]
                ),

            "spearman":
                float(
                    row[
                        "spearman_standardized_beta"
                    ]
                ),

            "sign_agreement":
                float(
                    row[
                        "sign_agreement"
                    ]
                ),

            "fdr_significance_agreement":
                float(
                    row[
                        "fdr_significance_agreement"
                    ]
                ),
        }
        for _, row
        in all_rows.iterrows()
    }
}

(
    OUT
    / "04_connectome_sensitivity_report.json"
).write_text(
    json.dumps(
        report,
        indent=2
    )
    + "\n"
)

print(
    out.to_string(
        index=False
    )
)

print()
print(
    json.dumps(
        report,
        indent=2
    )
)

print()
print(
    "PASS — Step 2 connectome sensitivity comparison complete."
)
PYEOF

chmod 750 \
  "$CODE/02_compare_connectome_sensitivities.py"

echo
echo "======================================================================"
echo "5. CREATE STEPS 3–5 FINALIZER"
echo "======================================================================"

cat > "$CODE/03_to_05_finalize_connectome.py" <<'PYEOF'
#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil

import pandas as pd

BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

ROOT = (
    BASE
    / "derivatives/connectomes/15_spatiotemporal_phenotype"
)

SENS = (
    BASE
    / "derivatives/connectomes/final_sensitivity"
)

CODE = (
    BASE
    / "code/connectome/final_sensitivity"
)

COMP = (
    SENS
    / "comparison/04_connectome_sensitivity_concordance.csv"
)

REPORT = (
    SENS
    / "comparison/04_connectome_sensitivity_report.json"
)

if not COMP.exists():
    raise RuntimeError(
        f"Missing sensitivity comparison: {COMP}"
    )

if not REPORT.exists():
    raise RuntimeError(
        f"Missing sensitivity report: {REPORT}"
    )

con = pd.read_csv(
    COMP
)

report = json.loads(
    REPORT.read_text()
)

if (
    report.get("status")
    != "PASS_CONNECTOME_FINAL_SENSITIVITY"
):
    raise RuntimeError(
        "Step 2 did not pass."
    )

# ============================================================
# STEP 3 — paper-ready package
# ============================================================

PAPER = (
    SENS
    / "paper_ready"
)

PAPER.mkdir(
    parents=True,
    exist_ok=True
)

required = {
    "primary_regional_model.csv":
        ROOT
        / "models/38_regional_multimodal_group_time.csv",

    "primary_regional_long.csv":
        ROOT
        / "multimodal/37c_regional_multimodal_long.csv",

    "connectome_sensitivity_concordance.csv":
        COMP,

    "connectome_sensitivity_report.json":
        REPORT,

    "visit_specific_scfc_model.csv":
        SENS
        / "visit_specific_scfc/models/"
          "38_regional_multimodal_group_time.csv",

    "raw_sift2_strength_model.csv":
        SENS
        / "raw_strength/models/"
          "38_regional_multimodal_group_time.csv",
}

for new_name, source in required.items():

    if not source.exists():
        raise RuntimeError(
            f"Missing package source: {source}"
        )

    shutil.copy2(
        source,
        PAPER / new_name
    )

# Discover finalized supporting products by exact filename.
support_names = [
    "00_FROZEN_multimodal_longitudinal_cohort.csv",
    "04_frozen_cohort_audit.csv",
    "12_structural_edge_nbs_summary.csv",
    "24_group_visit_graph_summary.csv",
    "21_global_graph_metrics.csv",
    "22_rich_club_curves.csv",
    "percolation_group_summary.csv",
    "percolation_vs_random.csv",
]

support_manifest = []

for name in support_names:

    matches = sorted(
        (
            BASE
            / "derivatives"
        ).rglob(name)
    )

    if not matches:
        support_manifest.append({
            "filename": name,
            "status": "NOT_FOUND",
            "source": "",
        })
        continue

    for k, src in enumerate(matches, 1):

        dst_name = (
            name
            if len(matches) == 1
            else
            f"{k:02d}_{name}"
        )

        shutil.copy2(
            src,
            PAPER / dst_name
        )

        support_manifest.append({
            "filename":
                name,

            "status":
                "COPIED",

            "source":
                str(src),

            "package_name":
                dst_name,
        })

pd.DataFrame(
    support_manifest
).to_csv(
    PAPER
    / "supporting_file_manifest.csv",
    index=False
)

# ============================================================
# STEP 4 — exact manuscript-ready text
# ============================================================

def pct(x):
    return f"{100 * float(x):.1f}%"

all_rows = con[
    con["contrast"]
    == "ALL"
].set_index(
    "analysis_family"
)

scfc_key = (
    "SCFC_fixed_M000_vs_visit_specific_neighborhood"
)

strength_key = (
    "regional_strength_log1p_SIFT2_vs_raw_SIFT2"
)

s = all_rows.loc[
    scfc_key
]

w = all_rows.loc[
    strength_key
]

methods = f"""# Connectome sensitivity analyses — manuscript update

## Supplementary Methods

Two targeted robustness analyses were performed after the primary longitudinal connectome analysis had been frozen. First, SC–FC coupling was recomputed using a visit-specific structural neighbourhood (SC > 0 at the corresponding visit) instead of the primary fixed M000 structural neighbourhood. Within the selected edge set, coupling remained defined as the Spearman correlation between log1p(SIFT2) structural weights and Fisher-z functional connectivity, followed by Fisher transformation. Second, regional structural strength was recomputed as the sum of raw SIFT2 weights rather than the primary sum of log1p(SIFT2) weights.

For both sensitivity analyses, the primary longitudinal inferential model was preserved exactly: outcome ~ group × visit + baseline age + sex, with a subject-specific random intercept. Prespecified contrasts comprised C9orf72-control differences at M000, M016 and M032 and group differences in longitudinal change for M000–M016, M016–M032 and M000–M032. Benjamini-Hochberg FDR correction was applied separately across 116 regions for each outcome and contrast.

Agreement with the primary analysis was quantified using Pearson and Spearman correlations between standardized regional effect maps, effect-direction agreement, top-20 absolute-effect overlap, and FDR-significance agreement.

## Supplementary Results

Changing the SC–FC coupling definition from a fixed M000 structural neighbourhood to a visit-specific structural neighbourhood yielded an overall Pearson correlation of {s['pearson_standardized_beta']:.3f} and Spearman correlation of {s['spearman_standardized_beta']:.3f} across standardized regional contrast estimates. Effect direction agreed for {pct(s['sign_agreement'])} of comparable estimates, and FDR-significance status agreed for {pct(s['fdr_significance_agreement'])}.

Changing regional structural strength from log1p(SIFT2) to raw SIFT2 yielded an overall Pearson correlation of {w['pearson_standardized_beta']:.3f} and Spearman correlation of {w['spearman_standardized_beta']:.3f} across standardized regional contrast estimates. Effect direction agreed for {pct(w['sign_agreement'])} of estimates, with {pct(w['fdr_significance_agreement'])} agreement in FDR-significance status.

The complete contrast-specific robustness results are provided in `connectome_sensitivity_concordance.csv`.
"""

(
    PAPER
    / "CONNECTOME_SENSITIVITY_MANUSCRIPT_TEXT.md"
).write_text(
    methods
)

# ============================================================
# STEP 5 — immutable freeze + hashes
# ============================================================

STAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

SNAP = (
    BASE
    / "code/connectome/run_snapshots"
    / f"{STAMP}_FINAL_CONNECTOME_SENSITIVITY"
)

SNAP.mkdir(
    parents=True,
    exist_ok=False
)

# Sensitivity code
for p in sorted(
    CODE.glob("*")
):
    if p.is_file():
        shutil.copy2(
            p,
            SNAP / p.name
        )

# Canonical primary scripts
primary_scripts = [
    BASE
    / "code/connectome/connectome_modelling/"
      "18_build_multimodal_longitudinal.py",

    BASE
    / "code/connectome/connectome_modelling/"
      "19_model_regional_trajectories.py",
]

for p in primary_scripts:
    if p.exists():
        shutil.copy2(
            p,
            SNAP
            / (
                "PRIMARY_"
                + p.name
            )
        )

# Final small outputs
for p in [
    COMP,
    REPORT,
    PAPER
    / "supporting_file_manifest.csv",
    PAPER
    / "CONNECTOME_SENSITIVITY_MANUSCRIPT_TEXT.md",
]:
    shutil.copy2(
        p,
        SNAP / p.name
    )


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


hash_rows = []

for p in sorted(
    SNAP.iterdir()
):
    if not p.is_file():
        continue

    hash_rows.append({
        "file":
            p.name,

        "sha256":
            sha256(p),

        "bytes":
            p.stat().st_size,
    })

pd.DataFrame(
    hash_rows
).to_csv(
    SNAP
    / "SHA256_FINAL_FREEZE.csv",
    index=False
)

# Paper-package hashes
paper_hashes = []

for p in sorted(
    PAPER.iterdir()
):
    if not p.is_file():
        continue

    paper_hashes.append({
        "file":
            p.name,

        "sha256":
            sha256(p),

        "bytes":
            p.stat().st_size,
    })

pd.DataFrame(
    paper_hashes
).to_csv(
    PAPER
    / "SHA256_PAPER_READY.csv",
    index=False
)

final_report = {
    "status":
        "PASS_FINAL_CONNECTOME_SENSITIVITY_FREEZE",

    "completed_steps": [
        "Step 2: connectome robustness",
        "Step 3: paper-ready results package",
        "Step 4: manuscript-ready sensitivity text",
        "Step 5: immutable reproducibility freeze",
    ],

    "sensitivity_report":
        str(REPORT),

    "paper_ready":
        str(PAPER),

    "snapshot":
        str(SNAP),

    "snapshot_hashes":
        str(
            SNAP
            / "SHA256_FINAL_FREEZE.csv"
        ),

    "paper_hashes":
        str(
            PAPER
            / "SHA256_PAPER_READY.csv"
        ),
}

(
    SENS
    / "FINAL_CONNECTOME_SENSITIVITY_REPORT.json"
).write_text(
    json.dumps(
        final_report,
        indent=2
    )
    + "\n"
)

(
    SENS
    / "FINAL_CONNECTOME_SENSITIVITY_COMPLETE"
).write_text(
    "PASS_FINAL_CONNECTOME_SENSITIVITY_FREEZE\n"
)

print(
    json.dumps(
        final_report,
        indent=2
    )
)

print()
print(
    "PASS — Steps 3, 4 and 5 complete."
)
PYEOF

chmod 750 \
  "$CODE/03_to_05_finalize_connectome.py"

echo
echo "======================================================================"
echo "6. CREATE SLURM WRAPPERS"
echo "======================================================================"

cat > "$CODE/02a_build.slurm" <<'EOF'
#!/bin/bash
#SBATCH --job-name=CONN_SENS_BUILD
#SBATCH --partition=compute
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -euo pipefail

/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python \
/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/final_sensitivity/02_build_connectome_sensitivities.py
EOF

cat > "$CODE/02b_scfc.slurm" <<'EOF'
#!/bin/bash
#SBATCH --job-name=CONN_SENS_SCFC
#SBATCH --partition=compute
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00

set -euo pipefail

/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python \
/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/final_sensitivity/02_model_visit_specific_scfc.py
EOF

cat > "$CODE/02c_raw.slurm" <<'EOF'
#!/bin/bash
#SBATCH --job-name=CONN_SENS_RAW
#SBATCH --partition=compute
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00

set -euo pipefail

/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python \
/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/final_sensitivity/02_model_raw_strength.py
EOF

cat > "$CODE/02d_compare.slurm" <<'EOF'
#!/bin/bash
#SBATCH --job-name=CONN_SENS_CMP
#SBATCH --partition=compute
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00

set -euo pipefail

/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python \
/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/final_sensitivity/02_compare_connectome_sensitivities.py
EOF

cat > "$CODE/03_to_05_finalize.slurm" <<'EOF'
#!/bin/bash
#SBATCH --job-name=CONN_SENS_FINAL
#SBATCH --partition=compute
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00

set -euo pipefail

/network/iss/levy/migliaccio/multiscale/data/paris_01/code/envs/prevdem/bin/python \
/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/final_sensitivity/03_to_05_finalize_connectome.py
EOF

chmod 750 \
  "$CODE/"*.slurm

echo
echo "======================================================================"
echo "7. STATIC VALIDATION BEFORE SUBMISSION"
echo "======================================================================"

"$PY" -m py_compile \
  "$CODE/02_build_connectome_sensitivities.py" \
  "$CODE/02_model_visit_specific_scfc.py" \
  "$CODE/02_model_raw_strength.py" \
  "$CODE/02_compare_connectome_sensitivities.py" \
  "$CODE/03_to_05_finalize_connectome.py"

for F in "$CODE/"*.slurm
do
    bash -n "$F"
done

find "$CODE" \
  -maxdepth 1 \
  -type f \
  -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  > "$CODE/SHA256_PRE_SUBMISSION.txt"

echo "PASS — Python compilation."
echo "PASS — SLURM syntax."
echo "PASS — pre-submission hashes."

echo
echo "======================================================================"
echo "8. SUBMIT STEPS 2–5"
echo "======================================================================"

JBUILD=$(
    sbatch \
      --parsable \
      --output="$LOG/build_%j.out" \
      --error="$LOG/build_%j.err" \
      "$CODE/02a_build.slurm"
)

JBUILD="${JBUILD%%;*}"

JSCFC=$(
    sbatch \
      --parsable \
      --dependency="afterok:${JBUILD}" \
      --output="$LOG/scfc_%j.out" \
      --error="$LOG/scfc_%j.err" \
      "$CODE/02b_scfc.slurm"
)

JSCFC="${JSCFC%%;*}"

JRAW=$(
    sbatch \
      --parsable \
      --dependency="afterok:${JBUILD}" \
      --output="$LOG/raw_%j.out" \
      --error="$LOG/raw_%j.err" \
      "$CODE/02c_raw.slurm"
)

JRAW="${JRAW%%;*}"

JCMP=$(
    sbatch \
      --parsable \
      --dependency="afterok:${JSCFC}:${JRAW}" \
      --output="$LOG/compare_%j.out" \
      --error="$LOG/compare_%j.err" \
      "$CODE/02d_compare.slurm"
)

JCMP="${JCMP%%;*}"

JFINAL=$(
    sbatch \
      --parsable \
      --dependency="afterok:${JCMP}" \
      --output="$LOG/final_%j.out" \
      --error="$LOG/final_%j.err" \
      "$CODE/03_to_05_finalize.slurm"
)

JFINAL="${JFINAL%%;*}"

cat > "$SENS/STEPS_2_TO_5_JOBS.env" <<EOF
STEP2_BUILD=$JBUILD
STEP2_SCFC_VISIT_SPECIFIC=$JSCFC
STEP2_RAW_STRENGTH=$JRAW
STEP2_COMPARE=$JCMP
STEPS3_TO_5_FINALIZE=$JFINAL
EOF

echo
echo "======================================================================"
echo "STEPS 2–5 QUEUED"
echo "======================================================================"

cat "$SENS/STEPS_2_TO_5_JOBS.env"

echo

squeue \
  -j "$JBUILD,$JSCFC,$JRAW,$JCMP,$JFINAL" \
  -o "%.20i %.24j %.10T %.12M %.40R"

