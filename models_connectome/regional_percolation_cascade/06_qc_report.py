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

required = [
    "analysis_subjects.csv",
    "roi_lookup.csv",
    "regional_topology_all_densities.csv.gz",
    "regional_percolation_impact_primary20.csv.gz",
    "regional_percolation_impact_summary.csv",
    "integrated_subject_node_table.csv.gz",
    "regional_transition_summary.csv",
    "models/integrated_primary_model_summary.txt",
    "models/integrated_network_resilience.csv",
    "models/model_comparison.csv",
    "integrated_subject_node_table_with_resilience.csv.gz",
    "regional_transition_resilience_final.csv",
    "top25_percolation_vulnerable_regions.csv",
    "top25_resilient_regions.csv",
    "top25_late_damage_regions.csv",
]
missing = [p for p in required if not (OUT/p).exists()]
if missing:
    raise RuntimeError("Missing outputs:\n" + "\n".join(missing))

impact = pd.read_csv(OUT/"regional_percolation_impact_primary20.csv.gz")
integ = pd.read_csv(OUT/"integrated_subject_node_table_with_resilience.csv.gz")
final = pd.read_csv(OUT/"regional_transition_resilience_final.csv")
models = pd.read_csv(OUT/"models/model_comparison.csv")

lines = []
def add(x=""):
    lines.append(str(x))

add("REGIONAL PERCOLATION + CASCADE QC REPORT")
add("="*68)
add(f"Manual exclusions configured: {cfg.get('manual_exclusions', [])}")
add(f"Impact rows: {len(impact)}")
add(f"Impact subjects: {impact['subject'].astype(str).nunique()}")
add(f"Impact visits: {sorted(impact['visit'].astype(str).unique())}")
add(f"Impact ROIs: {impact['node'].nunique()}")
add(f"Integrated rows: {len(integ)}")
add(f"Integrated subjects: {integ['subject'].astype(str).nunique()}")
add(f"Integrated ROIs: {integ['node'].nunique()}")
add(f"Exposure missing: {int(integ['exposure01_loo_signed'].isna().sum())}")
add(f"M016 impact missing: {int(integ['impact_composite_z_M016'].isna().sum())}")
add(f"Integrated resilience missing: {int(integ['integrated_network_resilience'].isna().sum())}")

num = impact.select_dtypes(include=[np.number])
add(f"Impact numeric inf count: {int(np.isinf(num.to_numpy()).sum())}")
add(f"Impact composite finite: {int(np.isfinite(impact['impact_composite_z']).sum())}/{len(impact)}")
add("")
add("MODEL COMPARISON")
add(models.to_string(index=False))
add("")
add("TOP 15 LATE-DAMAGE REGIONS")
add(final.nsmallest(15, "late_damage_rank")[
    ["node","roi","damage12_signed_median","impact_composite_z_M016_median",
     "median_integrated_resilience","transition_class"]
].to_string(index=False))
add("")
add("TOP 15 CANDIDATE RESILIENT REGIONS")
add(final.nsmallest(15, "resilience_rank")[
    ["node","roi","median_integrated_resilience","damage12_signed_median",
     "impact_composite_z_M016_median","transition_class"]
].to_string(index=False))

report = "\n".join(lines)
(OUT/"QC_REPORT.txt").write_text(report + "\n")
print(report)
print("\nPASS — package outputs complete.")
