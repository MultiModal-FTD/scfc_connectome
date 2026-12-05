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
