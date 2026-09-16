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

integrated = pd.read_csv(OUT/"integrated_subject_node_table.csv.gz")
res = pd.read_csv(OUT/"models"/"integrated_network_resilience.csv")
rs = pd.read_csv(OUT/"regional_transition_summary.csv")

for d in (integrated, res):
    d["subject"] = d["subject"].astype(str)
    d["node"] = pd.to_numeric(d["node"], errors="raise").astype(int)

x = integrated.merge(
    res[["subject","node","predicted_integrated_damage12","integrated_network_resilience"]],
    on=["subject","node"], how="left", validate="one_to_one"
)
x.to_csv(OUT/"integrated_subject_node_table_with_resilience.csv.gz", index=False, compression="gzip")

r2 = (
    res.groupby(["node","roi"], as_index=False)
    .agg(
        n=("subject","nunique"),
        mean_integrated_resilience=("integrated_network_resilience","mean"),
        median_integrated_resilience=("integrated_network_resilience","median"),
        sd_integrated_resilience=("integrated_network_resilience","std"),
        mean_predicted_damage=("predicted_integrated_damage12","mean"),
        mean_observed_damage=("damage12_signed","mean"),
    )
)

final = rs.merge(r2, on=["node","roi"], how="left", validate="one_to_one")
final["resilience_rank"] = final["median_integrated_resilience"].rank(
    method="average", ascending=False
)
final["late_damage_rank"] = final["damage12_signed_median"].rank(
    method="average", ascending=False
)
final["M016_percolation_vulnerability_rank"] = final[
    "impact_composite_z_M016_median"
].rank(method="average", ascending=False)

final = final.sort_values(["late_damage_rank","resilience_rank"])
final.to_csv(OUT/"regional_transition_resilience_final.csv", index=False)

top_vulnerable = final.nsmallest(25, "M016_percolation_vulnerability_rank")
top_resilient = final.nsmallest(25, "resilience_rank")
top_late = final.nsmallest(25, "late_damage_rank")

top_vulnerable.to_csv(OUT/"top25_percolation_vulnerable_regions.csv", index=False)
top_resilient.to_csv(OUT/"top25_resilient_regions.csv", index=False)
top_late.to_csv(OUT/"top25_late_damage_regions.csv", index=False)

print("PASS — final regional transition/resilience tables written.")
