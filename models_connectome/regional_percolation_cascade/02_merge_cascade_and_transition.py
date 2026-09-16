#!/usr/bin/env python3
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE/"config.json").read_text())
BASE = Path(cfg["base"])
ROOT = BASE / cfg["connectome_root"]
OUT = ROOT / cfg["output_dir"]

cascade = pd.read_csv(ROOT / cfg["cascade_csv"])
regional = pd.read_csv(ROOT / cfg["regional_changes_csv"])
impact = pd.read_csv(OUT/"regional_percolation_impact_primary20.csv.gz")
res_path = ROOT / cfg["existing_resilience_csv"]
old_res = pd.read_csv(res_path) if res_path.exists() else None

for d in (cascade, regional, impact):
    d["subject"] = d["subject"].astype(str)
    d["node"] = pd.to_numeric(d["node"], errors="raise").astype(int)

# No manual subject exclusions.
excluded = set(map(str, cfg.get("manual_exclusions", [])))
if excluded:
    raise RuntimeError("manual_exclusions must remain empty for this run.")

analysis_subjects = set(pd.read_csv(OUT/"analysis_subjects.csv")["subject"].astype(str))
cascade = cascade[cascade["subject"].isin(analysis_subjects)].copy()
impact = impact[impact["subject"].isin(analysis_subjects)].copy()
regional = regional[regional["subject"].isin(analysis_subjects)].copy()

# Pivot percolation impact by visit into subject-node predictors/trajectories.
keep_imp = [
    "subject","node","roi","visit",
    "impact_efficiency_relative","impact_lambda2_relative",
    "impact_giant_fraction",
    "impact_efficiency_z","impact_lambda2_z","impact_giant_z",
    "impact_composite_z","degree","strength",
]
imp = impact[keep_imp].copy()

wide_parts = []
for visit in cfg["visits"]:
    x = imp[imp["visit"] == visit].drop(columns="visit").copy()
    ren = {
        c: f"{c}_{visit}"
        for c in x.columns
        if c not in {"subject","node","roi"}
    }
    x = x.rename(columns=ren)
    if visit != cfg["visits"][0]:
        x = x.drop(columns="roi")
    wide_parts.append(x)

impw = wide_parts[0]
for x in wide_parts[1:]:
    impw = impw.merge(x, on=["subject","node"], how="inner", validate="one_to_one")

# Regional changes already contain both intervals; pivot useful fields.
rcols = [
    "subject","node","roi","interval",
    "damage_strength_raw","damage_strength_model","mean_edge_damage_model",
    "mean_positive_edge_damage_model","proportion_edges_declining_model"
]
rp = regional[rcols].copy()
rwide = None
for interval in ["M000_to_M016","M016_to_M032"]:
    x = rp[rp["interval"] == interval].drop(columns=["interval","roi"]).copy()
    suffix = "01" if interval == "M000_to_M016" else "12"
    x = x.rename(columns={
        c: f"{c}_{suffix}" for c in x.columns if c not in {"subject","node"}
    })
    rwide = x if rwide is None else rwide.merge(x, on=["subject","node"], how="outer", validate="one_to_one")

merged = cascade.merge(impw, on=["subject","node","roi"], how="left", validate="one_to_one")
merged = merged.merge(rwide, on=["subject","node"], how="left", validate="one_to_one")

if old_res is not None:
    old_res["subject"] = old_res["subject"].astype(str)
    old_res["node"] = pd.to_numeric(old_res["node"], errors="raise").astype(int)
    cols = ["subject","node","predicted_damage12","structural_resilience"]
    merged = merged.merge(
        old_res[cols].rename(columns={
            "predicted_damage12":"cascade_predicted_damage12",
            "structural_resilience":"cascade_structural_resilience",
        }),
        on=["subject","node"], how="left", validate="one_to_one"
    )

# Dynamic change in regional fragility.
for metric in ["impact_efficiency_relative","impact_lambda2_relative","impact_composite_z"]:
    merged[f"delta_{metric}_01"] = merged[f"{metric}_M016"] - merged[f"{metric}_M000"]
    merged[f"delta_{metric}_12"] = merged[f"{metric}_M032"] - merged[f"{metric}_M016"]
    merged[f"delta_{metric}_02"] = merged[f"{metric}_M032"] - merged[f"{metric}_M000"]

merged.to_csv(OUT/"integrated_subject_node_table.csv.gz", index=False, compression="gzip")

# Region-level descriptive transition table.
agg_cols = {
    "prior_self_damage01_signed":["mean","median"],
    "damage12_signed":["mean","median"],
    "exposure01_loo_signed":["mean","median"],
    "impact_composite_z_M000":["mean","median"],
    "impact_composite_z_M016":["mean","median"],
    "impact_composite_z_M032":["mean","median"],
    "impact_efficiency_relative_M016":["mean","median"],
    "impact_lambda2_relative_M016":["mean","median"],
}
if "cascade_structural_resilience" in merged.columns:
    agg_cols["cascade_structural_resilience"] = ["mean","median"]

rs = merged.groupby(["node","roi"]).agg(agg_cols)
rs.columns = ["_".join(c) for c in rs.columns]
rs = rs.reset_index()

rs["late_minus_early_damage"] = (
    rs["damage12_signed_median"] - rs["prior_self_damage01_signed_median"]
)
rs["impact_change_M032_minus_M000"] = (
    rs["impact_composite_z_M032_median"] - rs["impact_composite_z_M000_median"]
)

# Descriptive transition classes based on the prespecified top quartile.
q = float(cfg.get("transition_quantile", 0.75))
early_thr = rs["prior_self_damage01_signed_median"].quantile(q)
late_thr = rs["damage12_signed_median"].quantile(q)
early = rs["prior_self_damage01_signed_median"] >= early_thr
late = rs["damage12_signed_median"] >= late_thr
rs["transition_class"] = np.select(
    [early & late, early & ~late, ~early & late],
    ["persistent_high_damage","early_dominant","late_dominant"],
    default="lower_damage"
)

# Rankings: higher rank value means higher damage/impact/resilience.
for c in [
    "prior_self_damage01_signed_median",
    "damage12_signed_median",
    "exposure01_loo_signed_median",
    "impact_composite_z_M016_median",
    "impact_change_M032_minus_M000",
]:
    rs[f"rank_{c}"] = rs[c].rank(method="average", ascending=False)

rs.to_csv(OUT/"regional_transition_summary.csv", index=False)

print("Integrated rows:", len(merged), "subjects:", merged["subject"].nunique(), "ROIs:", merged["roi"].nunique())
print("Exposure missing:", int(merged["exposure01_loo_signed"].isna().sum()))
print("M016 impact missing:", int(merged["impact_composite_z_M016"].isna().sum()))
print("PASS — cascade/percolation/regional tables integrated.")
