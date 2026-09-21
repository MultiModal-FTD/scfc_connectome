#!/usr/bin/env python3

from pathlib import Path
import re, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")
ROOT = BASE / "derivatives/connectomes/15_spatiotemporal_phenotype"

STATIC = ROOT / "inputs/02_subject_static.csv"
INVENTORY = ROOT / "qc/04_connectome_matrix_inventory.csv"
ATLAS = BASE / "atlases/custom/atlas_schaefer100-17N_TianS1-16_merged/atlas_metadata.csv"

OUT = ROOT / "multimodal"
OUT.mkdir(parents=True, exist_ok=True)

VISITS = ["M000","M016","M032"]
NROI = 116
IU = np.triu_indices(NROI, k=1)
NEDGES = len(IU[0])

assert NEDGES == 6670

MIN_REGIONAL_EDGES = 10
MIN_GLOBAL_EDGES = 100


def canon(x):
    if pd.isna(x):
        return np.nan
    return re.sub(
        r"[^A-Z0-9]",
        "",
        re.sub(r"^SUB[-_]?", "", str(x).strip().upper())
    )


def fisher_z(r):
    if not np.isfinite(r):
        return np.nan
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def regional_scfc_coupling(sc_raw, fc_z, baseline_sc_mask):
    """
    Longitudinal regional SC-FC coupling using a FIXED M000
    structural neighborhood.

    For each ROI, edges are selected from:
        baseline_sc_mask[i, j] == True

    The same edges are then evaluated at M000/M016/M032.

    Later SC values are allowed to become zero and remain part
    of the correlation. Only unavailable FC values are excluded.

    Returns
    -------
    coupling_z : Fisher-z transformed Spearman rho
    rho_out    : raw Spearman rho
    n_used     : valid edges actually used at this visit
    n_baseline : number of edges in the fixed M000 neighborhood
    """
    coupling_z = np.full(NROI, np.nan, dtype=float)
    rho_out = np.full(NROI, np.nan, dtype=float)
    n_used = np.zeros(NROI, dtype=int)
    n_baseline = np.zeros(NROI, dtype=int)

    for i in range(NROI):

        base = baseline_sc_mask[i].copy()
        base[i] = False

        n_baseline[i] = int(base.sum())

        valid = (
            base &
            np.isfinite(sc_raw[i]) &
            np.isfinite(fc_z[i])
        )

        n = int(valid.sum())
        n_used[i] = n

        if n < MIN_REGIONAL_EDGES:
            continue

        x = np.log1p(sc_raw[i, valid])
        y = fc_z[i, valid]

        if np.unique(x).size < 3 or np.unique(y).size < 3:
            continue

        rho, _ = spearmanr(x, y)

        if np.isfinite(rho):
            rho_out[i] = rho
            coupling_z[i] = fisher_z(rho)

    return coupling_z, rho_out, n_used, n_baseline


def global_scfc_coupling(sc_raw, fc_z, baseline_edge_mask):
    """
    Global SC-FC coupling using the FIXED M000 structural edge set.

    Later structural edges may fall to zero; they remain in the
    calculation. Only unavailable FC values are excluded.
    """
    sc = sc_raw[IU].astype(float)
    fc = fc_z[IU].astype(float)

    base = baseline_edge_mask.astype(bool)

    valid = (
        base &
        np.isfinite(sc) &
        np.isfinite(fc)
    )

    n_baseline = int(base.sum())
    n_used = int(valid.sum())

    if n_used < MIN_GLOBAL_EDGES:
        return np.nan, np.nan, n_used, n_baseline

    x = np.log1p(sc[valid])
    y = fc[valid]

    if np.unique(x).size < 3 or np.unique(y).size < 3:
        return np.nan, np.nan, n_used, n_baseline

    rho, _ = spearmanr(x, y)

    if not np.isfinite(rho):
        return np.nan, np.nan, n_used, n_baseline

    return fisher_z(rho), rho, n_used, n_baseline


# ------------------------------------------------------------
# Frozen cohort
# ------------------------------------------------------------

s = pd.read_csv(STATIC)

if "subject_key" not in s.columns:
    s = s.rename(columns={"subject":"subject_key"})

s["subject_key"] = s["subject_key"].map(canon)

if "group" not in s.columns and "Group" in s.columns:
    s = s.rename(columns={"Group":"group"})

s["group"] = (
    s["group"]
    .astype(str)
    .str.upper()
    .replace({
        "CONTROL":"HC",
        "C9ORF72":"C9"
    })
)

s = (
    s[s["group"].isin(["HC","C9"])]
    .drop_duplicates("subject_key")
    .copy()
)

assert s["subject_key"].nunique() == 68

gc = (
    s.groupby("group")["subject_key"]
    .nunique()
    .to_dict()
)

assert gc == {"C9":40,"HC":28}, gc

subjects = sorted(s["subject_key"].tolist())

print("PASS — frozen cohort: C9=40, HC=28")


# ------------------------------------------------------------
# Atlas
# ------------------------------------------------------------

atlas = pd.read_csv(ATLAS).rename(
    columns={
        "roi":"region_id",
        "label":"region_name"
    }
)

atlas["region_id"] = pd.to_numeric(
    atlas["region_id"],
    errors="raise"
).astype(int)

atlas = (
    atlas.sort_values("region_id")
    .reset_index(drop=True)
)

assert atlas["region_id"].tolist() == list(range(1,117))
assert atlas.loc[99,"source"] == "Schaefer2018"
assert atlas.loc[100,"source"] == "Tian2020"

print("PASS — atlas: 116 regions")


# ------------------------------------------------------------
# Inventory
# ------------------------------------------------------------

inv = pd.read_csv(INVENTORY)

inv["subject_key"] = inv["subject_key"].map(canon)
inv["visit"] = inv["visit"].astype(str).str.upper()

inv = inv[
    inv["path"]
    .astype(str)
    .str.contains(
        "atlas116_scfc_connectomes.npz",
        regex=False
    )
].copy()

inv = inv[
    inv["subject_key"].isin(subjects) &
    inv["visit"].isin(VISITS)
].copy()

assert len(inv) == 68 * 3
assert not inv.duplicated(
    ["subject_key","visit"]
).any()

lookup = {
    (r.subject_key, r.visit): Path(r.path)
    for r in inv.itertuples()
}

print("PASS — 204 multimodal SC-FC files")


# ------------------------------------------------------------
# Allocate arrays
# ------------------------------------------------------------

S = len(subjects)
V = len(VISITS)

sc_edges = np.full(
    (S,V,NEDGES),
    np.nan,
    dtype=np.float32
)

fc_edges = np.full(
    (S,V,NEDGES),
    np.nan,
    dtype=np.float32
)

regional_rows = []
global_rows = []
visit_qc_rows = []


# ------------------------------------------------------------
# Extract multimodal data
# M000 structural connectivity defines the fixed longitudinal
# SC-FC coupling neighborhood for each subject.
# ------------------------------------------------------------

for si, sid in enumerate(subjects):

    group = s.loc[
        s["subject_key"].eq(sid),
        "group"
    ].iloc[0]

    # --------------------------------------------------------
    # First load all three visits for this subject
    # --------------------------------------------------------

    subject_data = {}

    for visit in VISITS:

        path = lookup[(sid, visit)]
        z = np.load(path)

        if "sift2" not in z.files:
            raise RuntimeError(f"sift2 missing: {path}")

        if "fc_z" not in z.files:
            raise RuntimeError(f"fc_z missing: {path}")

        sc_raw = np.asarray(z["sift2"], dtype=float)
        fc = np.asarray(z["fc_z"], dtype=float)

        assert sc_raw.shape == (NROI, NROI)
        assert fc.shape == (NROI, NROI)

        # Structural connectivity is complete.
        sc_raw = np.nan_to_num(
            sc_raw,
            nan=0,
            posinf=0,
            neginf=0
        )

        sc_raw = (sc_raw + sc_raw.T) / 2
        np.fill_diagonal(sc_raw, 0)

        # Preserve genuinely unavailable FC.
        if np.isfinite(fc).any():
            fc = (fc + fc.T) / 2
            np.fill_diagonal(fc, np.nan)
        else:
            fc[:] = np.nan

        subject_data[visit] = {
            "path": path,
            "sc_raw": sc_raw,
            "fc": fc,
        }

    # --------------------------------------------------------
    # FIXED M000 structural neighborhood
    # --------------------------------------------------------

    sc0 = subject_data["M000"]["sc_raw"]

    baseline_sc_mask = (
        np.isfinite(sc0) &
        (sc0 > 0)
    )

    np.fill_diagonal(
        baseline_sc_mask,
        False
    )

    baseline_edge_mask = baseline_sc_mask[IU]

    # --------------------------------------------------------
    # Evaluate every visit using exactly that M000 edge set
    # --------------------------------------------------------

    for vi, visit in enumerate(VISITS):

        path = subject_data[visit]["path"]
        sc_raw = subject_data[visit]["sc_raw"]
        fc = subject_data[visit]["fc"]

        sc_log = np.log1p(sc_raw)

        sc_edges[si, vi, :] = sc_log[IU]
        fc_edges[si, vi, :] = fc[IU]

        # Regional structural strength:
        # preserve the full observed structural graph.
        sc_strength = np.nansum(
            sc_log,
            axis=1
        )

        # Regional functional summaries
        if np.isfinite(fc).any():

            fc_mean = np.nanmean(
                fc,
                axis=1
            )

            fc_abs = np.nanmean(
                np.abs(fc),
                axis=1
            )

        else:

            fc_mean = np.full(
                NROI,
                np.nan
            )

            fc_abs = np.full(
                NROI,
                np.nan
            )

        # Fixed-baseline regional SC-FC coupling
        (
            scfc_z,
            scfc_rho,
            scfc_n,
            scfc_n_baseline
        ) = regional_scfc_coupling(
            sc_raw,
            fc,
            baseline_sc_mask
        )

        # Fixed-baseline global SC-FC coupling
        (
            glob_z,
            glob_rho,
            glob_n,
            glob_n_baseline
        ) = global_scfc_coupling(
            sc_raw,
            fc,
            baseline_edge_mask
        )

        fc_upper = fc[IU]

        n_fc_missing = int(
            np.isnan(fc_upper).sum()
        )

        visit_qc_rows.append({
            "subject_key": sid,
            "group": group,
            "visit": visit,

            "fc_missing_edges":
                n_fc_missing,

            "fc_available_edges":
                int(np.isfinite(fc_upper).sum()),

            "fc_scan_complete_missing":
                n_fc_missing == NEDGES,

            "regional_scfc_missing":
                int(np.isnan(scfc_z).sum()),

            "regional_scfc_valid":
                int(np.isfinite(scfc_z).sum()),

            "regional_scfc_min_edges":
                int(scfc_n.min()),

            "regional_scfc_median_edges":
                float(np.median(scfc_n)),

            "regional_scfc_median_baseline_edges":
                float(np.median(scfc_n_baseline)),

            "global_scfc_edges_used":
                glob_n,

            "global_scfc_baseline_edges":
                glob_n_baseline,

            "source_file":
                str(path)
        })

        for rid in range(1, NROI + 1):

            regional_rows.append({
                "subject_key": sid,
                "group": group,
                "visit": visit,

                "region_id": rid,

                "region_name":
                    atlas.loc[rid - 1, "region_name"],

                "network":
                    atlas.loc[rid - 1, "network"],

                "hemisphere":
                    atlas.loc[rid - 1, "hemisphere"],

                "structure":
                    atlas.loc[rid - 1, "structure"],

                "sc_strength_log":
                    sc_strength[rid - 1],

                "fc_mean_z":
                    fc_mean[rid - 1],

                "fc_mean_abs_z":
                    fc_abs[rid - 1],

                "scfc_coupling_rho":
                    scfc_rho[rid - 1],

                "scfc_coupling_z":
                    scfc_z[rid - 1],

                "scfc_n_edges":
                    int(scfc_n[rid - 1]),

                "scfc_baseline_edges":
                    int(scfc_n_baseline[rid - 1])
            })

        global_rows.append({
            "subject_key": sid,
            "group": group,
            "visit": visit,

            "sc_mean_edge_log":
                float(
                    np.nanmean(
                        sc_log[IU]
                    )
                ),

            "fc_mean_edge_z":
                float(
                    np.nanmean(
                        fc_upper
                    )
                )
                if np.isfinite(fc_upper).any()
                else np.nan,

            "fc_mean_abs_edge_z":
                float(
                    np.nanmean(
                        np.abs(fc_upper)
                    )
                )
                if np.isfinite(fc_upper).any()
                else np.nan,

            "scfc_global_coupling_rho":
                glob_rho,

            "scfc_global_coupling_z":
                glob_z,

            "scfc_global_n_edges":
                glob_n,

            "scfc_global_baseline_edges":
                glob_n_baseline
        })


# ------------------------------------------------------------
# Save canonical edge arrays
# ------------------------------------------------------------

np.savez_compressed(
    OUT/"37_multimodal_edge_arrays.npz",
    sc_log1p=sc_edges,
    fc_z=fc_edges,
    subjects=np.asarray(subjects),
    visits=np.asarray(VISITS),
    edge_i=IU[0],
    edge_j=IU[1]
)


# ------------------------------------------------------------
# Subject order
# ------------------------------------------------------------

subject_order = (
    s.set_index("subject_key")
    .loc[subjects]
    .reset_index()
)

subject_order.insert(
    0,
    "array_index",
    np.arange(len(subject_order))
)

subject_order.to_csv(
    OUT/"37a_subject_order.csv",
    index=False
)


# ------------------------------------------------------------
# Edge lookup
# ------------------------------------------------------------

edge_lookup = pd.DataFrame({
    "edge_index":np.arange(NEDGES),
    "node_i":IU[0],
    "node_j":IU[1],
    "roi_i":IU[0]+1,
    "roi_j":IU[1]+1,
    "region_i":[
        atlas.loc[i,"region_name"]
        for i in IU[0]
    ],
    "region_j":[
        atlas.loc[j,"region_name"]
        for j in IU[1]
    ],
    "network_i":[
        atlas.loc[i,"network"]
        for i in IU[0]
    ],
    "network_j":[
        atlas.loc[j,"network"]
        for j in IU[1]
    ],
})

edge_lookup.to_csv(
    OUT/"37b_edge_lookup.csv",
    index=False
)


# ------------------------------------------------------------
# Regional table
# ------------------------------------------------------------

regional = pd.DataFrame(
    regional_rows
)

assert len(regional) == 68 * 3 * 116

assert (
    regional
    .groupby(["subject_key","visit"])
    .size()
    .eq(116)
    .all()
)

regional.to_csv(
    OUT/"37c_regional_multimodal_long.csv",
    index=False
)


# ------------------------------------------------------------
# Global table
# ------------------------------------------------------------

global_df = pd.DataFrame(
    global_rows
)

assert len(global_df) == 68 * 3

global_df.to_csv(
    OUT/"37d_global_multimodal_long.csv",
    index=False
)


# ------------------------------------------------------------
# Detailed subject-visit QC
# ------------------------------------------------------------

visit_qc = pd.DataFrame(
    visit_qc_rows
)

visit_qc.to_csv(
    OUT/"37e_subject_visit_multimodal_QC.csv",
    index=False
)


# ------------------------------------------------------------
# Regional coupling support QC
# ------------------------------------------------------------

regional_qc = (
    regional
    .groupby(["visit","group"])
    .agg(
        rows=("region_id","size"),
        valid_scfc=("scfc_coupling_z",
                    lambda x:int(x.notna().sum())),
        missing_scfc=("scfc_coupling_z",
                      lambda x:int(x.isna().sum())),
        median_edges_used=("scfc_n_edges","median"),
        min_edges_used=("scfc_n_edges","min")
    )
    .reset_index()
)

regional_qc.to_csv(
    OUT/"37f_regional_scfc_QC.csv",
    index=False
)


# ------------------------------------------------------------
# Overall QC
# ------------------------------------------------------------

qc = pd.DataFrame([
    ["subjects", len(subjects)],
    ["visits", len(VISITS)],
    ["regions", NROI],
    ["unique_edges", NEDGES],
    ["regional_rows", len(regional)],
    ["global_rows", len(global_df)],
    ["SC_missing_edges",
     int(np.isnan(sc_edges).sum())],
    ["FC_missing_edges",
     int(np.isnan(fc_edges).sum())],
    ["FC_fully_missing_subject_visits",
     int(
         visit_qc[
             "fc_scan_complete_missing"
         ].sum()
     )],
    ["SCFC_missing_regions",
     int(
         regional[
             "scfc_coupling_z"
         ].isna().sum()
     )],
], columns=["metric","value"])

qc.to_csv(
    OUT/"37g_multimodal_QC_summary.csv",
    index=False
)


# ------------------------------------------------------------
# Final audit
# ------------------------------------------------------------

print("\nPASS — multimodal longitudinal layer rebuilt")

print(
    "SC array:",
    sc_edges.shape
)

print(
    "FC array:",
    fc_edges.shape
)

print(
    "Regional rows:",
    len(regional)
)

print(
    "Global rows:",
    len(global_df)
)

print("\nQC SUMMARY")
print(
    qc.to_string(
        index=False
    )
)

print("\nFULLY MISSING FC SUBJECT-VISITS")

missing_visits = visit_qc[
    visit_qc[
        "fc_scan_complete_missing"
    ]
]

if len(missing_visits):
    print(
        missing_visits[
            [
                "subject_key",
                "group",
                "visit",
                "fc_missing_edges"
            ]
        ].to_string(
            index=False
        )
    )
else:
    print("None")

print("\nREGIONAL SC-FC QC")

print(
    regional_qc.to_string(
        index=False
    )
)

print("\nSaved:")
for p in [
    OUT/"37_multimodal_edge_arrays.npz",
    OUT/"37a_subject_order.csv",
    OUT/"37b_edge_lookup.csv",
    OUT/"37c_regional_multimodal_long.csv",
    OUT/"37d_global_multimodal_long.csv",
    OUT/"37e_subject_visit_multimodal_QC.csv",
    OUT/"37f_regional_scfc_QC.csv",
    OUT/"37g_multimodal_QC_summary.csv",
]:
    print(" ", p)
