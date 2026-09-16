#!/usr/bin/env python3

from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")
CONN = BASE / "derivatives/connectomes"
OUT = CONN / "14_edge_spatiotemporal"
OUT.mkdir(parents=True, exist_ok=True)

STRUCT = (
    CONN /
    "09_structural_longitudinal" /
    "structural_longitudinal_all.npz"
)

ROI_FILE = (
    CONN /
    "13_regional_percolation_cascade" /
    "roi_lookup.csv"
)

REGIONAL = (
    CONN /
    "13_regional_percolation_cascade" /
    "integrated_subject_node_table_with_resilience.csv.gz"
)

# ============================================================
# 1. LOAD STRUCTURAL LONGITUDINAL OBJECT
# ============================================================

z = np.load(STRUCT, allow_pickle=False)

raw = np.asarray(z["structural_raw"], dtype=float)
model = np.asarray(z["structural_model"], dtype=float)
subjects_all = z["subjects"].astype(str)
visits = z["visits"].astype(str)
presence = z["presence"].astype(bool)

required_visits = ["M000", "M016", "M032"]

if visits.tolist() != required_visits:
    raise RuntimeError(
        f"Unexpected visit order: {visits.tolist()}"
    )

if raw.shape[-2:] != (116, 116):
    raise RuntimeError(
        f"Unexpected structural shape: {raw.shape}"
    )

complete = presence.all(axis=1)

subjects = subjects_all[complete]
raw = raw[complete]
model = model[complete]

if len(subjects) != 70:
    raise RuntimeError(
        f"Expected 70 complete3 subjects, found {len(subjects)}"
    )

# ============================================================
# 2. CANONICAL EDGE COORDINATES
# ============================================================

roi = (
    pd.read_csv(ROI_FILE)
    .sort_values("node")
    .reset_index(drop=True)
)

if len(roi) != 116:
    raise RuntimeError("Expected 116 ROIs.")

if roi["node"].tolist() != list(range(116)):
    raise RuntimeError(
        "ROI node ordering is not canonical 0..115."
    )

roi_names = roi["roi"].astype(str).to_numpy()

edge_i, edge_j = np.triu_indices(116, k=1)

if len(edge_i) != 6670:
    raise RuntimeError("Expected 6670 undirected edges.")

edge_id = np.arange(6670, dtype=int)

edge_lookup = pd.DataFrame({
    "edge_id": edge_id,
    "node_i": edge_i,
    "node_j": edge_j,
    "roi_i": roi_names[edge_i],
    "roi_j": roi_names[edge_j],
})

edge_lookup["pair"] = (
    edge_lookup["roi_i"] +
    "--" +
    edge_lookup["roi_j"]
)

edge_lookup.to_csv(
    OUT / "edge_lookup_6670.csv",
    index=False
)

# ============================================================
# 3. VECTORIZE STRUCTURAL CONNECTOMES
# ============================================================

raw_edge = raw[:, :, edge_i, edge_j]
model_edge = model[:, :, edge_i, edge_j]

expected_model = np.log1p(raw_edge)

if not np.allclose(
    model_edge,
    expected_model,
    rtol=1e-10,
    atol=1e-10,
    equal_nan=True
):
    mx = np.nanmax(
        np.abs(model_edge - expected_model)
    )
    raise RuntimeError(
        f"structural_model != log1p(raw); max diff={mx}"
    )

if not np.isfinite(model_edge).all():
    raise RuntimeError(
        "Non-finite values found in structural_model."
    )

# ============================================================
# 4. SPATIOTEMPORAL EDGE DAMAGE
#
# POSITIVE = DECLINE / CONNECTION LOSS
# NEGATIVE = STRENGTHENING / RELATIVE PRESERVATION
#
# Existing delta_model convention:
#       later - earlier
#
# Disease damage convention here:
#       earlier - later
# ============================================================

M0 = model_edge[:, 0, :]
M1 = model_edge[:, 1, :]
M2 = model_edge[:, 2, :]

R0 = raw_edge[:, 0, :]
R1 = raw_edge[:, 1, :]
R2 = raw_edge[:, 2, :]

delta_model01 = M1 - M0
delta_model12 = M2 - M1
delta_model02 = M2 - M0

damage01_signed = M0 - M1
damage12_signed = M1 - M2
damage02_signed = M0 - M2

damage01_positive = np.maximum(
    damage01_signed, 0.0
)

damage12_positive = np.maximum(
    damage12_signed, 0.0
)

damage02_positive = np.maximum(
    damage02_signed, 0.0
)

# Positive acceleration =
# greater edge loss during M016->M032
# than during M000->M016.
damage_acceleration = (
    damage12_signed -
    damage01_signed
)

# ============================================================
# 5. REGIONAL ENDPOINT FEATURES
#
# These are imaging-derived features only.
# No age / sex / cognition / genes are included yet.
# ============================================================

reg = pd.read_csv(
    REGIONAL,
    dtype={"subject": str}
)

reg["subject"] = reg["subject"].astype(str)

if reg["subject"].nunique() != 70:
    raise RuntimeError(
        "Regional table does not contain 70 subjects."
    )

if reg["node"].nunique() != 116:
    raise RuntimeError(
        "Regional table does not contain 116 nodes."
    )

candidate_features = [
    "exposure01_loo_signed",
    "prior_self_damage01_signed",
    "impact_composite_z_M016",
    "impact_efficiency_z_M016",
    "impact_lambda2_z_M016",
    "log1p_baseline_strength_raw",
    "damage12_signed",
    "predicted_integrated_damage12",
    "integrated_network_resilience",
]

feature_names = [
    c for c in candidate_features
    if c in reg.columns
]

print(
    "Regional endpoint features:",
    feature_names
)

F = len(feature_names)

node_features = np.full(
    (len(subjects), 116, F),
    np.nan,
    dtype=float
)

for si, subject in enumerate(subjects):

    x = (
        reg.loc[
            reg["subject"] == subject,
            ["node"] + feature_names
        ]
        .sort_values("node")
    )

    if len(x) != 116:
        raise RuntimeError(
            f"{subject}: expected 116 regional rows, "
            f"found {len(x)}"
        )

    if x["node"].tolist() != list(range(116)):
        raise RuntimeError(
            f"{subject}: node ordering mismatch."
        )

    if F:
        node_features[si] = (
            x[feature_names]
            .apply(
                pd.to_numeric,
                errors="coerce"
            )
            .to_numpy(dtype=float)
        )

# Endpoint feature arrays:
# subjects x edges x regional features

endpoint_i = node_features[:, edge_i, :]
endpoint_j = node_features[:, edge_j, :]

both_finite = (
    np.isfinite(endpoint_i) &
    np.isfinite(endpoint_j)
)

endpoint_mean = np.where(
    both_finite,
    (endpoint_i + endpoint_j) / 2.0,
    np.nan
)

endpoint_max = np.where(
    both_finite,
    np.maximum(endpoint_i, endpoint_j),
    np.nan
)

endpoint_min = np.where(
    both_finite,
    np.minimum(endpoint_i, endpoint_j),
    np.nan
)

endpoint_absdiff = np.where(
    both_finite,
    np.abs(endpoint_i - endpoint_j),
    np.nan
)

# ============================================================
# 6. GROUP EDGE PHENOTYPES
#
# These 6670-edge maps are especially useful later for
# transcriptomic / molecular spatial analyses.
# ============================================================

summary = edge_lookup.copy()

def add_summary(name, x):
    summary[f"{name}_mean"] = np.nanmean(x, axis=0)
    summary[f"{name}_median"] = np.nanmedian(x, axis=0)
    summary[f"{name}_sd"] = np.nanstd(
        x, axis=0, ddof=1
    )

add_summary(
    "damage01_signed",
    damage01_signed
)

add_summary(
    "damage12_signed",
    damage12_signed
)

add_summary(
    "damage02_signed",
    damage02_signed
)

add_summary(
    "damage_acceleration",
    damage_acceleration
)

summary["prop_declining_01"] = np.mean(
    damage01_signed > 0,
    axis=0
)

summary["prop_declining_12"] = np.mean(
    damage12_signed > 0,
    axis=0
)

summary["prop_declining_02"] = np.mean(
    damage02_signed > 0,
    axis=0
)

summary["baseline_model_median"] = np.nanmedian(
    M0,
    axis=0
)

summary["baseline_raw_median"] = np.nanmedian(
    R0,
    axis=0
)

# Add group-level endpoint regional features
for fi, feature in enumerate(feature_names):

    summary[
        f"endpoint_{feature}_median"
    ] = np.nanmedian(
        endpoint_mean[:, :, fi],
        axis=0
    )

summary.to_csv(
    OUT / "edge_group_spatiotemporal_summary.csv.gz",
    index=False,
    compression="gzip"
)

# ============================================================
# 7. SUBJECT-LEVEL EDGE QC SUMMARY
# ============================================================

qc_rows = []

for si, subject in enumerate(subjects):

    for interval, d in [
        ("M000_to_M016", damage01_signed),
        ("M016_to_M032", damage12_signed),
        ("M000_to_M032", damage02_signed),
    ]:

        v = d[si]

        qc_rows.append({
            "subject": subject,
            "interval": interval,
            "n_edges": len(v),
            "n_finite": int(
                np.isfinite(v).sum()
            ),
            "mean_damage_signed":
                float(np.nanmean(v)),
            "median_damage_signed":
                float(np.nanmedian(v)),
            "proportion_declining":
                float(np.mean(v > 0)),
            "proportion_strengthening":
                float(np.mean(v < 0)),
        })

pd.DataFrame(qc_rows).to_csv(
    OUT / "subject_edge_damage_qc.csv",
    index=False
)

# ============================================================
# 8. MASTER NPZ
# ============================================================

np.savez_compressed(
    OUT / "edge_spatiotemporal_master.npz",

    subjects=subjects,
    visits=visits,

    edge_id=edge_id,
    edge_i=edge_i,
    edge_j=edge_j,
    roi_i=roi_names[edge_i],
    roi_j=roi_names[edge_j],

    structural_raw=raw_edge,
    structural_model=model_edge,

    delta_model01=delta_model01,
    delta_model12=delta_model12,
    delta_model02=delta_model02,

    damage01_signed=damage01_signed,
    damage12_signed=damage12_signed,
    damage02_signed=damage02_signed,

    damage01_positive=damage01_positive,
    damage12_positive=damage12_positive,
    damage02_positive=damage02_positive,

    damage_acceleration=damage_acceleration,

    regional_feature_names=np.asarray(
        feature_names,
        dtype=str
    ),

    endpoint_feature_mean=endpoint_mean,
    endpoint_feature_max=endpoint_max,
    endpoint_feature_min=endpoint_min,
    endpoint_feature_absdiff=endpoint_absdiff,
    endpoint_feature_both_finite=both_finite,
)

# ============================================================
# 9. METADATA
# ============================================================

metadata = {

    "version": "1.0",

    "cohort": {
        "structural_subjects_total":
            int(len(subjects_all)),
        "complete_three_wave_subjects":
            int(len(subjects)),
        "manual_exclusions": [],
    },

    "atlas": {
        "n_rois": 116,
        "n_edges": 6670,
        "edge_definition":
            "upper triangle, np.triu_indices(116,k=1)",
    },

    "visits": visits.tolist(),

    "structural_layer": {
        "raw":
            "SIFT2-weighted structural connectivity",
        "model":
            "log1p(raw SIFT2)",
    },

    "sign_convention": {
        "delta_model":
            "later minus earlier",
        "damage_signed":
            "earlier minus later",
        "positive_damage":
            "connection decline / structural loss",
        "negative_damage":
            "relative preservation or strengthening",
    },

    "intervals": {
        "damage01":
            "M000 minus M016 in log1p-SIFT2 space",
        "damage12":
            "M016 minus M032 in log1p-SIFT2 space",
        "damage02":
            "M000 minus M032 in log1p-SIFT2 space",
        "damage_acceleration":
            "damage12 minus damage01",
    },

    "regional_endpoint_features":
        feature_names,

    "covariate_status": {
        "age_adjusted": False,
        "sex_adjusted": False,
        "cognition_included": False,
        "genotype_included": False,
        "transcriptomics_included": False,
    },

    "important_note":
        "This is the frozen imaging-derived edge feature "
        "foundation, not the final covariate-adjusted "
        "predictive model."
}

with open(
    OUT / "edge_spatiotemporal_metadata.json",
    "w"
) as f:
    json.dump(
        metadata,
        f,
        indent=2
    )

# ============================================================
# 10. FINAL QC
# ============================================================

print(
    "\n============================================================"
)

print(
    "EDGE SPATIOTEMPORAL FOUNDATION"
)

print(
    "============================================================"
)

print(
    "subjects:",
    len(subjects)
)

print(
    "ROIs:",
    116
)

print(
    "edges:",
    6670
)

print(
    "raw shape:",
    raw_edge.shape
)

print(
    "model shape:",
    model_edge.shape
)

print(
    "damage01 shape:",
    damage01_signed.shape
)

print(
    "damage12 shape:",
    damage12_signed.shape
)

print(
    "endpoint feature shape:",
    endpoint_mean.shape
)

print(
    "regional features:",
    feature_names
)

print(
    "\nDamage medians:"
)

print(
    "01:",
    float(
        np.nanmedian(
            damage01_signed
        )
    )
)

print(
    "12:",
    float(
        np.nanmedian(
            damage12_signed
        )
    )
)

print(
    "02:",
    float(
        np.nanmedian(
            damage02_signed
        )
    )
)

print(
    "\nFraction declining:"
)

print(
    "01:",
    float(
        np.mean(
            damage01_signed > 0
        )
    )
)

print(
    "12:",
    float(
        np.mean(
            damage12_signed > 0
        )
    )
)

print(
    "02:",
    float(
        np.mean(
            damage02_signed > 0
        )
    )
)

print(
    "\nMissing endpoint-feature cells:",
    int(
        np.isnan(
            endpoint_mean
        ).sum()
    )
)

print(
    "\nWROTE:"
)

for p in sorted(OUT.iterdir()):
    print(
        " ",
        p.name,
        f"{p.stat().st_size/1024/1024:.2f} MB"
    )

print(
    "\nPASS — frozen 70-subject / "
    "6670-edge spatiotemporal foundation built."
)
