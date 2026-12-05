#!/usr/bin/env python3

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ============================================================
# Paths
# ============================================================

BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")

ROOT = BASE / "derivatives/connectomes/15_spatiotemporal_phenotype"
MM = ROOT / "multimodal"

REGIONAL_FILE = Path('/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/final_sensitivity/inputs/02_visit_specific_scfc_regional.csv')
STATIC_FILE = Path('/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/15_spatiotemporal_phenotype/inputs/02_subject_static.csv')

MODELS = Path('/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/final_sensitivity/visit_specific_scfc/models')
SPATIAL = Path('/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/final_sensitivity/visit_specific_scfc/spatial_vectors')
QC = Path('/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/final_sensitivity/visit_specific_scfc/qc')

for d in [MODELS, SPATIAL, QC]:
    d.mkdir(parents=True, exist_ok=True)

OUT_MODEL = MODELS / "38_regional_multimodal_group_time.csv"
OUT_TRAJ = MODELS / "38b_regional_multimodal_adjusted_trajectories.csv"
OUT_NORM = SPATIAL / "39_regional_multimodal_HC_M000_reference.csv"
OUT_SPATIAL = SPATIAL / "40_regional_multimodal_spatial_vectors_long.csv"
OUT_WIDE = SPATIAL / "41_regional_multimodal_beta_vectors_wide.csv"
OUT_SUPPORT = QC / "09_regional_multimodal_model_support.csv"
OUT_FAIL = QC / "10_regional_multimodal_model_failures.csv"

VISITS = ["M000", "M016", "M032"]

OUTCOMES = [
    "scfc_coupling_z",
]

CONTRASTS = [
    "C9-HC_M000",
    "C9-HC_M016",
    "C9-HC_M032",
    "DiD_M000-M016",
    "DiD_M016-M032",
    "DiD_M000-M032",
]

TIME_MONTHS = {
    "M000": 0,
    "M016": 16,
    "M032": 32,
}


# ============================================================
# Helpers
# ============================================================

def canon(x):
    if pd.isna(x):
        return np.nan
    return re.sub(
        r"[^A-Z0-9]",
        "",
        re.sub(r"^SUB[-_]?", "", str(x).strip().upper())
    )


def find_col(df, candidates, label):
    for c in candidates:
        if c in df.columns:
            return c
    raise RuntimeError(
        f"Could not find {label}. Tried: {candidates}\n"
        f"Available columns:\n{list(df.columns)}"
    )


def fit_mixed_model(df, outcome):
    """
    Random-intercept mixed model.

    Primary optimizer: lbfgs
    Fallbacks: bfgs, powell
    """

    formula = (
        f"{outcome} ~ "
        "C(group, Treatment(reference='HC')) * "
        "C(visit, Treatment(reference='M000')) + "
        "baseline_age + C(sex)"
    )

    model = smf.mixedlm(
        formula,
        data=df,
        groups=df["subject_key"],
        re_formula="1"
    )

    last_error = None

    for method in ["lbfgs", "bfgs", "powell"]:

        try:

            res = model.fit(
                reml=False,
                method=method,
                maxiter=1000,
                disp=False
            )

            if np.all(np.isfinite(res.fe_params.values)):
                return res, method

        except Exception as e:
            last_error = e

    raise RuntimeError(
        f"MixedLM failed. Last error: {last_error}"
    )


def fixed_design_row(result, group, visit, age, sex):
    """
    Build one fixed-effect design row using the exact Patsy
    design specification used by the fitted model.
    """

    new = pd.DataFrame({
        "group": [group],
        "visit": [visit],
        "baseline_age": [age],
        "sex": [sex],
    })

    design_info = result.model.data.design_info

    X = patsy.build_design_matrices(
        [design_info],
        new,
        return_type="dataframe"
    )[0]

    fe_names = list(result.fe_params.index)

    return X.loc[:, fe_names].iloc[0].to_numpy(dtype=float)


def linear_contrast(result, L):
    """
    Fixed-effect linear contrast.
    """

    fe_names = list(result.fe_params.index)

    beta = result.fe_params.loc[fe_names].to_numpy(dtype=float)

    cov = result.cov_params().loc[
        fe_names,
        fe_names
    ].to_numpy(dtype=float)

    est = float(L @ beta)

    var = float(L @ cov @ L)

    if not np.isfinite(var) or var < 0:
        return est, np.nan, np.nan, np.nan

    se = float(np.sqrt(var))

    if se == 0:
        return est, se, np.nan, np.nan

    z = est / se
    p = 2 * norm.sf(abs(z))

    return est, se, z, p


def adjusted_mean(result, x):
    """
    Adjusted population mean from fixed effects only.
    """

    fe_names = list(result.fe_params.index)

    beta = result.fe_params.loc[fe_names].to_numpy(dtype=float)

    cov = result.cov_params().loc[
        fe_names,
        fe_names
    ].to_numpy(dtype=float)

    est = float(x @ beta)

    var = float(x @ cov @ x)

    se = np.sqrt(var) if np.isfinite(var) and var >= 0 else np.nan

    return est, se


# ============================================================
# Load regional data
# ============================================================

regional = pd.read_csv(REGIONAL_FILE)
static = pd.read_csv(STATIC_FILE)

assert len(regional) == 68 * 3 * 116
assert regional["region_id"].nunique() == 116

regional["subject_key"] = regional["subject_key"].map(canon)

if "subject_key" not in static.columns:
    static = static.rename(columns={"subject": "subject_key"})

static["subject_key"] = static["subject_key"].map(canon)


# ============================================================
# Resolve covariates
# ============================================================

AGE_COL = find_col(
    static,
    ["baseline_age", "age_baseline", "baselineage", "age"],
    "baseline age"
)

SEX_COL = find_col(
    static,
    ["sex", "Sex", "SEX", "sexe"],
    "sex"
)

cov = static[
    ["subject_key", AGE_COL, SEX_COL]
].copy()

cov = cov.rename(
    columns={
        AGE_COL: "baseline_age",
        SEX_COL: "sex"
    }
)

cov = cov.drop_duplicates("subject_key")

cov["baseline_age"] = pd.to_numeric(
    cov["baseline_age"],
    errors="coerce"
)

cov["sex"] = cov["sex"].astype(str)

regional = regional.merge(
    cov,
    on="subject_key",
    how="left",
    validate="many_to_one"
)

if regional["baseline_age"].isna().any():
    bad = regional.loc[
        regional["baseline_age"].isna(),
        "subject_key"
    ].unique()

    raise RuntimeError(
        f"Missing baseline age for subjects: {bad}"
    )

print(
    f"PASS — regional table: {len(regional)} rows, "
    f"{regional.subject_key.nunique()} subjects, "
    f"{regional.region_id.nunique()} regions"
)

print(
    f"PASS — covariates: baseline_age={AGE_COL}, sex={SEX_COL}"
)


# ============================================================
# HC M000 normative reference
#
# IMPORTANT:
# This is visualization scaling only.
# It does NOT replace Group × Visit inference.
# ============================================================

norm_rows = []

for outcome in OUTCOMES:

    ref = regional[
        (regional["group"] == "HC") &
        (regional["visit"] == "M000")
    ]

    for rid, d in ref.groupby("region_id"):

        values = pd.to_numeric(
            d[outcome],
            errors="coerce"
        ).dropna()

        norm_rows.append({
            "outcome": outcome,
            "region_id": int(rid),
            "region_name": d["region_name"].iloc[0],
            "network": d["network"].iloc[0],
            "hemisphere": d["hemisphere"].iloc[0],
            "structure": d["structure"].iloc[0],
            "HC_M000_n": int(len(values)),
            "HC_M000_mean": (
                float(values.mean())
                if len(values)
                else np.nan
            ),
            "HC_M000_sd": (
                float(values.std(ddof=1))
                if len(values) > 1
                else np.nan
            ),
        })

norm_ref = pd.DataFrame(norm_rows)
norm_ref.to_csv(OUT_NORM, index=False)

print("PASS — HC M000 normative references created")


# ============================================================
# Fit 4 outcomes × 116 regions
# ============================================================

model_rows = []
traj_rows = []
support_rows = []
failure_rows = []

for outcome in OUTCOMES:

    print(f"\nMODELLING: {outcome}")

    for rid in range(1, 117):

        d0 = regional[
            regional["region_id"] == rid
        ].copy()

        metadata = {
            "region_id": rid,
            "region_name": d0["region_name"].iloc[0],
            "network": d0["network"].iloc[0],
            "hemisphere": d0["hemisphere"].iloc[0],
            "structure": d0["structure"].iloc[0],
        }

        d = d0[
            [
                "subject_key",
                "group",
                "visit",
                "baseline_age",
                "sex",
                outcome
            ]
        ].copy()

        d[outcome] = pd.to_numeric(
            d[outcome],
            errors="coerce"
        )

        # No imputation.
        d = d.dropna(
            subset=[
                outcome,
                "group",
                "visit",
                "baseline_age",
                "sex"
            ]
        )

        d = d[
            d["group"].isin(["HC", "C9"]) &
            d["visit"].isin(VISITS)
        ].copy()

        # ----------------------------------------------------
        # Record actual support
        # ----------------------------------------------------

        counts = (
            d.groupby(
                ["group", "visit"],
                observed=True
            )
            .size()
            .to_dict()
        )

        support_rows.append({
            "outcome": outcome,
            **metadata,
            "n_obs": len(d),
            "n_subjects": d["subject_key"].nunique(),

            "HC_M000_n": counts.get(("HC", "M000"), 0),
            "HC_M016_n": counts.get(("HC", "M016"), 0),
            "HC_M032_n": counts.get(("HC", "M032"), 0),

            "C9_M000_n": counts.get(("C9", "M000"), 0),
            "C9_M016_n": counts.get(("C9", "M016"), 0),
            "C9_M032_n": counts.get(("C9", "M032"), 0),
        })

        # Need both groups and sufficient longitudinal support.
        if (
            d["subject_key"].nunique() < 10
            or d["group"].nunique() < 2
            or d["visit"].nunique() < 2
        ):

            failure_rows.append({
                "outcome": outcome,
                **metadata,
                "reason": "insufficient model support"
            })

            continue

        try:

            result, optimizer = fit_mixed_model(
                d,
                outcome
            )

        except Exception as e:

            failure_rows.append({
                "outcome": outcome,
                **metadata,
                "reason": str(e)
            })

            continue

        # ----------------------------------------------------
        # Adjusted reference covariates
        # ----------------------------------------------------

        ref_age = float(
            d["baseline_age"].mean()
        )

        ref_sex = (
            d["sex"]
            .mode()
            .iloc[0]
        )

        # ----------------------------------------------------
        # Design rows:
        #
        # HC0  HC16  HC32
        # C90  C916  C932
        # ----------------------------------------------------

        x = {}

        for group in ["HC", "C9"]:

            for visit in VISITS:

                x[(group, visit)] = fixed_design_row(
                    result,
                    group,
                    visit,
                    ref_age,
                    ref_sex
                )

        # ----------------------------------------------------
        # Model-adjusted trajectories
        # ----------------------------------------------------

        for group in ["HC", "C9"]:

            for visit in VISITS:

                est, se = adjusted_mean(
                    result,
                    x[(group, visit)]
                )

                traj_rows.append({
                    "outcome": outcome,
                    **metadata,

                    "group": group,
                    "visit": visit,
                    "time_months": TIME_MONTHS[visit],

                    "estimate": est,
                    "se": se,

                    "ci_low": (
                        est - 1.96 * se
                        if np.isfinite(se)
                        else np.nan
                    ),

                    "ci_high": (
                        est + 1.96 * se
                        if np.isfinite(se)
                        else np.nan
                    ),

                    "reference_age": ref_age,
                    "reference_sex": ref_sex,
                    "optimizer": optimizer,
                    "converged": bool(result.converged),
                    "n_obs": int(result.nobs),
                    "n_subjects": d["subject_key"].nunique(),
                })

        # ----------------------------------------------------
        # Contrasts
        # ----------------------------------------------------

        L = {}

        # Cross-sectional group differences
        L["C9-HC_M000"] = (
            x[("C9", "M000")] -
            x[("HC", "M000")]
        )

        L["C9-HC_M016"] = (
            x[("C9", "M016")] -
            x[("HC", "M016")]
        )

        L["C9-HC_M032"] = (
            x[("C9", "M032")] -
            x[("HC", "M032")]
        )

        # Difference-in-differences
        L["DiD_M000-M016"] = (
            (
                x[("C9", "M016")] -
                x[("C9", "M000")]
            )
            -
            (
                x[("HC", "M016")] -
                x[("HC", "M000")]
            )
        )

        L["DiD_M016-M032"] = (
            (
                x[("C9", "M032")] -
                x[("C9", "M016")]
            )
            -
            (
                x[("HC", "M032")] -
                x[("HC", "M016")]
            )
        )

        L["DiD_M000-M032"] = (
            (
                x[("C9", "M032")] -
                x[("C9", "M000")]
            )
            -
            (
                x[("HC", "M032")] -
                x[("HC", "M000")]
            )
        )

        # Normative HC-M000 SD for display scaling
        rr = norm_ref[
            (norm_ref["outcome"] == outcome) &
            (norm_ref["region_id"] == rid)
        ]

        hc_sd = (
            float(rr["HC_M000_sd"].iloc[0])
            if len(rr)
            else np.nan
        )

        for cname in CONTRASTS:

            est, se, zval, pval = linear_contrast(
                result,
                L[cname]
            )

            if (
                np.isfinite(hc_sd)
                and hc_sd > 0
            ):
                est_hc_sd = est / hc_sd
                se_hc_sd = (
                    se / hc_sd
                    if np.isfinite(se)
                    else np.nan
                )
            else:
                est_hc_sd = np.nan
                se_hc_sd = np.nan

            model_rows.append({
                "outcome": outcome,
                **metadata,

                "contrast": cname,

                "estimate": est,
                "se": se,
                "z": zval,
                "p": pval,

                "estimate_HC_M000_SD": est_hc_sd,
                "se_HC_M000_SD": se_hc_sd,

                "HC_M000_SD": hc_sd,

                "n_obs": int(result.nobs),
                "n_subjects": d["subject_key"].nunique(),

                "optimizer": optimizer,
                "converged": bool(result.converged),
            })

    print(
        f"  finished {outcome}"
    )


# ============================================================
# Results
# ============================================================

results = pd.DataFrame(model_rows)

if results.empty:
    raise RuntimeError(
        "No regional models succeeded."
    )


# ============================================================
# BH-FDR:
# separately for each outcome × contrast across 116 ROIs
# ============================================================

results["q"] = np.nan
results["fdr_significant"] = False

for (outcome, contrast), idx in results.groupby(
    ["outcome", "contrast"]
).groups.items():

    idx = list(idx)

    p = results.loc[idx, "p"].to_numpy(dtype=float)
    valid = np.isfinite(p)

    if valid.sum() == 0:
        continue

    reject, q, _, _ = multipletests(
        p[valid],
        alpha=0.05,
        method="fdr_bh"
    )

    result_idx = np.asarray(idx)[valid]

    results.loc[result_idx, "q"] = q
    results.loc[result_idx, "fdr_significant"] = reject


results = results.sort_values(
    ["outcome", "contrast", "region_id"]
)

results.to_csv(
    OUT_MODEL,
    index=False
)


# ============================================================
# Trajectories
# ============================================================

trajectories = pd.DataFrame(traj_rows)

trajectories = trajectories.sort_values(
    ["outcome", "region_id", "group", "time_months"]
)

trajectories.to_csv(
    OUT_TRAJ,
    index=False
)


# ============================================================
# Spatial vectors for main figures
#
# MAIN THREE COLUMNS:
# M000          = C9-HC_M000
# M000→M016     = DiD_M000-M016
# M000→M032     = DiD_M000-M032
# ============================================================

main_map = {
    "C9-HC_M000": "M000",
    "DiD_M000-M016": "M000-M016",
    "DiD_M000-M032": "M000-M032",
}

spatial = results[
    results["contrast"].isin(main_map)
].copy()

spatial["figure_stage"] = spatial["contrast"].map(
    main_map
)

spatial["figure_stage_order"] = spatial[
    "figure_stage"
].map({
    "M000": 0,
    "M000-M016": 1,
    "M000-M032": 2,
})

spatial = spatial.sort_values(
    [
        "outcome",
        "figure_stage_order",
        "region_id"
    ]
)

spatial.to_csv(
    OUT_SPATIAL,
    index=False
)


# ============================================================
# Wide beta vectors
# ============================================================

wide = spatial.pivot_table(
    index=[
        "outcome",
        "region_id",
        "region_name",
        "network",
        "hemisphere",
        "structure"
    ],
    columns="figure_stage",
    values="estimate_HC_M000_SD"
).reset_index()

wide.columns.name = None

wide.to_csv(
    OUT_WIDE,
    index=False
)


# ============================================================
# Support + failure QC
# ============================================================

support = pd.DataFrame(
    support_rows
)

support.to_csv(
    OUT_SUPPORT,
    index=False
)

failures = pd.DataFrame(
    failure_rows
)

failures.to_csv(
    OUT_FAIL,
    index=False
)


# ============================================================
# Final audit
# ============================================================

expected_models = (
    len(OUTCOMES)
    * 116
    * len(CONTRASTS)
)

print("\nPASS — regional multimodal modelling complete")

print(
    f"Successful contrast rows: "
    f"{len(results)}/{expected_models}"
)

print(
    f"Successful outcome-region models: "
    f"{len(results) // len(CONTRASTS)}/"
    f"{len(OUTCOMES) * 116}"
)

print(
    f"Failures: {len(failures)}"
)

print("\nFDR q<0.05 counts:")

sig = (
    results.groupby(
        ["outcome", "contrast"]
    )["fdr_significant"]
    .sum()
    .astype(int)
)

print(sig.to_string())

print("\nMinimum model support by outcome:")

mins = (
    support.groupby("outcome")
    [["n_obs", "n_subjects"]]
    .min()
)

print(mins.to_string())

print("\nSaved:")
for p in [
    OUT_MODEL,
    OUT_TRAJ,
    OUT_NORM,
    OUT_SPATIAL,
    OUT_WIDE,
    OUT_SUPPORT,
    OUT_FAIL,
]:
    print(" ", p)
