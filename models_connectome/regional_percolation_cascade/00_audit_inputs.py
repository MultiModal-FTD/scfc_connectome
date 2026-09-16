#!/usr/bin/env python3
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / "config.json").read_text())
BASE = Path(cfg["base"])
ROOT = BASE / cfg["connectome_root"]

def req(rel):
    p = ROOT / rel
    if not p.exists():
        raise FileNotFoundError(p)
    return p

print("=" * 72)
print("REGIONAL PERCOLATION + CASCADE INPUT AUDIT")
print("=" * 72)
print("BASE:", BASE)
print("Manual exclusions:", cfg.get("manual_exclusions", []))
if cfg.get("manual_exclusions"):
    raise RuntimeError("This package is configured for no manual exclusions. Clear manual_exclusions.")

npz_path = req(cfg["structural_npz"])
reg_path = req(cfg["regional_changes_csv"])
cas_path = req(cfg["cascade_csv"])
perc_meta = req(cfg["percolation_metadata_json"])
res_path = ROOT / cfg["existing_resilience_csv"]

z = np.load(npz_path, allow_pickle=True)
needed = {"structural_raw", "subjects", "visits", "presence"}
missing = needed - set(z.files)
if missing:
    raise RuntimeError(f"structural NPZ missing keys: {sorted(missing)}")

A = np.asarray(z["structural_raw"], float)
subjects = z["subjects"].astype(str)
visits = z["visits"].astype(str)
presence = z["presence"].astype(bool)

if A.ndim != 4 or A.shape[-2:] != (cfg["n_nodes"], cfg["n_nodes"]):
    raise RuntimeError(f"Unexpected structural_raw shape {A.shape}")
if A.shape[:2] != presence.shape:
    raise RuntimeError(f"presence shape {presence.shape} incompatible with {A.shape}")
if len(subjects) != A.shape[0] or len(visits) != A.shape[1]:
    raise RuntimeError("subject/visit dimensions do not match structural_raw")

reg = pd.read_csv(reg_path)
cas = pd.read_csv(cas_path)
required_reg = {
    "subject","interval","node","roi","damage_strength_raw","damage_strength_model",
    "mean_edge_damage_model","mean_positive_edge_damage_model",
    "proportion_edges_declining_model"
}
required_cas = {
    "subject","node","roi","log1p_baseline_strength_raw",
    "prior_self_damage01_signed","prior_self_damage01_positive",
    "exposure01_loo_signed","exposure01_loo_positive",
    "damage12_signed","damage12_positive","n_baseline_neighbors"
}
if not required_reg.issubset(reg.columns):
    raise RuntimeError("regional_changes_long.csv missing: " + str(sorted(required_reg-set(reg.columns))))
if not required_cas.issubset(cas.columns):
    raise RuntimeError("cascade_exposure_long.csv missing: " + str(sorted(required_cas-set(cas.columns))))

cas["subject"] = cas["subject"].astype(str)
reg["subject"] = reg["subject"].astype(str)
cas["node"] = pd.to_numeric(cas["node"], errors="raise").astype(int)
reg["node"] = pd.to_numeric(reg["node"], errors="raise").astype(int)

if cas["node"].min() != 0 or cas["node"].max() != cfg["n_nodes"] - 1:
    raise RuntimeError("Cascade node numbering is not 0..115.")
roi_map = cas[["node","roi"]].drop_duplicates()
if roi_map["node"].nunique() != cfg["n_nodes"] or roi_map["roi"].nunique() != cfg["n_nodes"]:
    raise RuntimeError("Expected one unique ROI label for each of 116 nodes.")

complete = set(cas["subject"].unique())
struct_subjects = set(subjects)
not_struct = sorted(complete - struct_subjects)
if not_struct:
    raise RuntimeError(f"Cascade subjects absent from structural NPZ: {not_struct}")

vmap = {v:i for i,v in enumerate(visits)}
for v in cfg["visits"]:
    if v not in vmap:
        raise RuntimeError(f"Required visit {v} absent from structural NPZ.")

complete3 = []
for s in sorted(complete):
    si = int(np.where(subjects == s)[0][0])
    if all(presence[si, vmap[v]] for v in cfg["visits"]):
        complete3.append(s)

print("Structural NPZ:", npz_path)
print("structural_raw:", A.shape)
print("subjects in structural NPZ:", len(subjects))
print("visits:", list(visits))
print("Cascade rows:", len(cas))
print("Cascade subjects:", cas["subject"].nunique())
print("Complete-3 intersection:", len(complete3))
print("Regional-change rows:", len(reg), "subjects:", reg["subject"].nunique())
print("Existing resilience:", res_path if res_path.exists() else "not present (optional)")

meta = json.loads(perc_meta.read_text())
print("Percolation cohort:", meta.get("cohort"))
print("Percolation n_subjects:", meta.get("n_subjects"))
print("Percolation densities:", meta.get("densities"))
print("Percolation primary density:", meta.get("primary_density_for_random_null"))
print("Package primary impact density:", cfg["primary_impact_density"])

if len(complete3) != cas["subject"].nunique():
    raise RuntimeError(
        f"Cascade contains {cas['subject'].nunique()} subjects but only {len(complete3)} "
        "have all three structural visits."
    )

out = ROOT / cfg["output_dir"]
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"subject": complete3}).to_csv(out/"analysis_subjects.csv", index=False)
roi_map.sort_values("node").to_csv(out/"roi_lookup.csv", index=False)

print("\nPASS — inputs are mutually compatible; no subjects are manually excluded.")
