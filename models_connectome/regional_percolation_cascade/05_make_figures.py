#!/usr/bin/env python3
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE/"config.json").read_text())
BASE = Path(cfg["base"])
ROOT = BASE / cfg["connectome_root"]
OUT = ROOT / cfg["output_dir"]
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

final = pd.read_csv(OUT/"regional_transition_resilience_final.csv")
impact = pd.read_csv(OUT/"regional_percolation_impact_summary.csv")
subject = pd.read_csv(OUT/"integrated_subject_node_table_with_resilience.csv.gz")

# 1. Early vs late regional damage
fig, ax = plt.subplots(figsize=(7.2, 6.3))
ax.scatter(
    final["prior_self_damage01_signed_median"],
    final["damage12_signed_median"],
    s=24, alpha=0.8
)
ax.axvline(final["prior_self_damage01_signed_median"].quantile(.75), linewidth=1)
ax.axhline(final["damage12_signed_median"].quantile(.75), linewidth=1)
top = final.nsmallest(12, "late_damage_rank")
for _, r in top.iterrows():
    ax.annotate(
        str(r["roi"]),
        (r["prior_self_damage01_signed_median"], r["damage12_signed_median"]),
        fontsize=6
    )
ax.set_xlabel("Median regional damage, M000→M016")
ax.set_ylabel("Median regional damage, M016→M032")
ax.set_title("Regional temporal ordering of structural damage")
fig.tight_layout()
fig.savefig(FIG/"fig01_early_vs_late_damage.png", dpi=300)
plt.close(fig)

# 2. Percolation impact trajectory for top M032-vulnerable regions
p = impact.pivot_table(
    index=["node","roi"], columns="visit",
    values="mean_impact_composite_z"
).reset_index()
p["max_abs"] = p[["M000","M016","M032"]].abs().max(axis=1)
p = p.nlargest(20, "max_abs")
fig, ax = plt.subplots(figsize=(8.2, 6.3))
x = np.arange(3)
for _, r in p.iterrows():
    ax.plot(x, [r["M000"],r["M016"],r["M032"]], marker="o", linewidth=1, alpha=.7)
ax.set_xticks(x, ["M000","M016","M032"])
ax.set_ylabel("Mean regional percolation-impact composite z")
ax.set_title("Regional percolation vulnerability trajectories")
fig.tight_layout()
fig.savefig(FIG/"fig02_percolation_impact_trajectories.png", dpi=300)
plt.close(fig)

# 3. Exposure vs later damage
d = subject[
    np.isfinite(subject["exposure01_loo_signed"]) &
    np.isfinite(subject["damage12_signed"])
].copy()
fig, ax = plt.subplots(figsize=(7.2, 6.3))
ax.scatter(d["exposure01_loo_signed"], d["damage12_signed"], s=6, alpha=.18)
ax.set_xlabel("Prior network exposure (M000→M016, LOSO)")
ax.set_ylabel("Later regional damage (M016→M032)")
ax.set_title("Cascade exposure and later structural damage")
fig.tight_layout()
fig.savefig(FIG/"fig03_exposure_vs_later_damage.png", dpi=300)
plt.close(fig)

# 4. Integrated resilience by region
f = final.sort_values("median_integrated_resilience", ascending=False).head(30)
fig, ax = plt.subplots(figsize=(8.4, 7.2))
y = np.arange(len(f))
ax.barh(y, f["median_integrated_resilience"])
ax.set_yticks(y, f["roi"], fontsize=6)
ax.invert_yaxis()
ax.set_xlabel("Median integrated network resilience\n(predicted damage − observed damage)")
ax.set_title("Regions showing less damage than expected")
fig.tight_layout()
fig.savefig(FIG/"fig04_regional_resilience_top30.png", dpi=300)
plt.close(fig)

print("PASS — 4 descriptive figures written at 300 DPI.")
