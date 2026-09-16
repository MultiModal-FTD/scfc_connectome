#!/usr/bin/env python3
from __future__ import annotations
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / "config.json").read_text())
BASE = Path(cfg["base"])
ROOT = BASE / cfg["connectome_root"]
OUT = ROOT / cfg["output_dir"]
OUT.mkdir(parents=True, exist_ok=True)

N = int(cfg["n_nodes"])
DENSITIES = [float(x) for x in cfg["topology_densities"]]
PRIMARY = float(cfg["primary_impact_density"])
REF_VISIT = cfg["reference_visit"]
VISITS_WANTED = list(cfg["visits"])

def clean_matrix(A):
    A = np.asarray(A, dtype=float).copy()
    A[~np.isfinite(A)] = 0.0
    A[A < 0] = 0.0
    A = (A + A.T) / 2.0
    np.fill_diagonal(A, 0.0)
    return A

def top_density_mask(ref, density):
    iu = np.triu_indices_from(ref, 1)
    vals = ref[iu]
    m = len(vals)
    k = max(1, int(round(float(density) * m)))
    order = np.argsort(vals, kind="mergesort")[::-1]
    chosen = order[:k]
    mask = np.zeros_like(ref, dtype=bool)
    ii = iu[0][chosen]
    jj = iu[1][chosen]
    mask[ii, jj] = True
    mask[jj, ii] = True
    np.fill_diagonal(mask, False)
    return mask

def graph_metrics(W):
    W = clean_matrix(W)
    n = W.shape[0]
    binary = (W > 0).astype(np.int8)
    ncomp, labels = connected_components(csr_matrix(binary), directed=False, return_labels=True)
    sizes = np.bincount(labels, minlength=ncomp)
    giant = int(sizes.max()) if sizes.size else 0
    giant_frac = giant / n if n else np.nan

    strength = W.sum(axis=1)
    L = np.diag(strength) - W
    eig = np.linalg.eigvalsh(L)
    eig[eig < 0] = 0.0
    lambda2 = float(eig[1]) if n >= 2 else np.nan

    dist = np.zeros_like(W, dtype=float)
    nz = W > 0
    dist[nz] = 1.0 / np.maximum(W[nz], np.finfo(float).eps)
    D = shortest_path(csr_matrix(dist), directed=False, unweighted=False)
    off = ~np.eye(n, dtype=bool)
    good = np.isfinite(D) & (D > 0) & off
    inv = np.zeros_like(D)
    inv[good] = 1.0 / D[good]
    efficiency = float(inv[off].mean()) if n > 1 else np.nan

    degree = binary.sum(axis=1).astype(int)
    return {
        "giant_fraction": giant_frac,
        "n_components": int(ncomp),
        "lambda2": lambda2,
        "global_efficiency": efficiency,
        "degree": degree,
        "strength": strength,
    }

def zscore_within(x):
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    good = np.isfinite(x)
    if good.sum() < 2:
        return out
    mu = x[good].mean()
    sd = x[good].std(ddof=0)
    if sd <= 0:
        out[good] = 0.0
    else:
        out[good] = (x[good] - mu) / sd
    return out

# Loaded separately in workers from a temporary compact NPZ.
WORK_NPZ = OUT / "_regional_impact_worker_data.npz"

def worker(task):
    subject, visit, density = task
    z = np.load(WORK_NPZ, allow_pickle=False)
    subjects = z["subjects"].astype(str)
    visits = z["visits"].astype(str)
    mats = z["mats"]
    mask_names = z["mask_names"].astype(str)
    masks = z["masks"].astype(bool)

    si = int(np.where(subjects == subject)[0][0])
    vi = int(np.where(visits == visit)[0][0])
    mi = int(np.where(mask_names == f"{density:.6f}")[0][0])

    A = clean_matrix(mats[si, vi])
    mask = masks[mi]
    W = A * mask

    full = graph_metrics(W)
    degree = full["degree"]
    strength = full["strength"]

    rows = []
    impact_eff = np.full(N, np.nan)
    impact_l2 = np.full(N, np.nan)
    impact_giant = np.full(N, np.nan)

    for node in range(N):
        keep = np.arange(N) != node
        Wm = W[np.ix_(keep, keep)]
        gm = graph_metrics(Wm)

        if np.isfinite(full["global_efficiency"]) and full["global_efficiency"] > 0:
            impact_eff[node] = (
                full["global_efficiency"] - gm["global_efficiency"]
            ) / full["global_efficiency"]

        if np.isfinite(full["lambda2"]) and full["lambda2"] > 1e-12:
            impact_l2[node] = (
                full["lambda2"] - gm["lambda2"]
            ) / full["lambda2"]

        # Giant component normalized to each graph's own remaining node count.
        impact_giant[node] = full["giant_fraction"] - gm["giant_fraction"]

    z_eff = zscore_within(impact_eff)
    z_l2 = zscore_within(impact_l2)
    z_giant = zscore_within(impact_giant)
    composite = np.nanmean(np.vstack([z_eff, z_l2, z_giant]), axis=0)

    for node in range(N):
        rows.append({
            "subject": subject,
            "visit": visit,
            "density": density,
            "node": node,
            "degree": int(degree[node]),
            "strength": float(strength[node]),
            "full_giant_fraction": float(full["giant_fraction"]),
            "full_n_components": int(full["n_components"]),
            "full_lambda2": float(full["lambda2"]),
            "full_global_efficiency": float(full["global_efficiency"]),
            "impact_efficiency_relative": float(impact_eff[node]) if np.isfinite(impact_eff[node]) else np.nan,
            "impact_lambda2_relative": float(impact_l2[node]) if np.isfinite(impact_l2[node]) else np.nan,
            "impact_giant_fraction": float(impact_giant[node]) if np.isfinite(impact_giant[node]) else np.nan,
            "impact_efficiency_z": float(z_eff[node]) if np.isfinite(z_eff[node]) else np.nan,
            "impact_lambda2_z": float(z_l2[node]) if np.isfinite(z_l2[node]) else np.nan,
            "impact_giant_z": float(z_giant[node]) if np.isfinite(z_giant[node]) else np.nan,
            "impact_composite_z": float(composite[node]) if np.isfinite(composite[node]) else np.nan,
        })
    return rows

# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
struct = np.load(ROOT / cfg["structural_npz"], allow_pickle=True)
A = np.asarray(struct["structural_raw"], float)
subjects_all = struct["subjects"].astype(str)
visits_all = struct["visits"].astype(str)
presence = struct["presence"].astype(bool)

analysis_subjects = pd.read_csv(OUT/"analysis_subjects.csv")["subject"].astype(str).tolist()
roi = pd.read_csv(OUT/"roi_lookup.csv")
roi["node"] = roi["node"].astype(int)

vmap = {v:i for i,v in enumerate(visits_all)}
smap = {s:i for i,s in enumerate(subjects_all)}

# Fixed baseline reference built from all available M000 scans, matching the
# fixed-baseline-reference logic of the preceding percolation stage.
rvi = vmap[REF_VISIT]
baseline = []
for si in range(len(subjects_all)):
    if presence[si, rvi]:
        baseline.append(clean_matrix(A[si, rvi]))
if not baseline:
    raise RuntimeError("No baseline matrices found.")
reference = np.nanmean(np.stack(baseline), axis=0)
reference = clean_matrix(reference)

masks = []
for d in DENSITIES:
    masks.append(top_density_mask(reference, d))
masks = np.stack(masks)

# Restrict worker tensor to the complete-3 cascade cohort and requested visits.
mats = np.empty((len(analysis_subjects), len(VISITS_WANTED), N, N), float)
for si, s in enumerate(analysis_subjects):
    oi = smap[s]
    for vi, v in enumerate(VISITS_WANTED):
        oj = vmap[v]
        if not presence[oi, oj]:
            raise RuntimeError(f"Missing {s} {v} despite analysis cohort definition.")
        mats[si, vi] = clean_matrix(A[oi, oj])

np.savez_compressed(
    WORK_NPZ,
    subjects=np.asarray(analysis_subjects, dtype="U32"),
    visits=np.asarray(VISITS_WANTED, dtype="U8"),
    mats=mats,
    mask_names=np.asarray([f"{d:.6f}" for d in DENSITIES], dtype="U16"),
    masks=masks,
)

# Basic topology across all three densities is cheap; impact is calculated
# only at the primary density (0.20 by default) to keep the regional LOO
# analysis tractable and aligned with the primary percolation density.
topology_rows = []
for si, s in enumerate(analysis_subjects):
    for vi, v in enumerate(VISITS_WANTED):
        A0 = mats[si, vi]
        for mi, d in enumerate(DENSITIES):
            W = A0 * masks[mi]
            gm = graph_metrics(W)
            for node in range(N):
                topology_rows.append({
                    "subject": s, "visit": v, "density": d, "node": node,
                    "degree": int(gm["degree"][node]),
                    "strength": float(gm["strength"][node]),
                    "full_giant_fraction": gm["giant_fraction"],
                    "full_n_components": gm["n_components"],
                    "full_lambda2": gm["lambda2"],
                    "full_global_efficiency": gm["global_efficiency"],
                })

topology = pd.DataFrame(topology_rows).merge(roi, on="node", how="left", validate="many_to_one")
topology.to_csv(OUT/"regional_topology_all_densities.csv.gz", index=False, compression="gzip")

tasks = [(s, v, PRIMARY) for s in analysis_subjects for v in VISITS_WANTED]
n_jobs = min(int(cfg.get("n_jobs", 1)), os.cpu_count() or 1, len(tasks))
print(f"Regional LOO impact: {len(tasks)} subject-visit graphs at density={PRIMARY}, workers={n_jobs}")

all_rows = []
with ProcessPoolExecutor(max_workers=n_jobs) as ex:
    for k, rows in enumerate(ex.map(worker, tasks), 1):
        all_rows.extend(rows)
        if k % 10 == 0 or k == len(tasks):
            print(f"completed {k}/{len(tasks)} graphs", flush=True)

impact = pd.DataFrame(all_rows).merge(roi, on="node", how="left", validate="many_to_one")
impact.to_csv(OUT/"regional_percolation_impact_primary20.csv.gz", index=False, compression="gzip")

# Cohort/regional summaries.
summary = (
    impact.groupby(["visit","node","roi"], as_index=False)
    .agg(
        n=("subject","nunique"),
        mean_impact_efficiency=("impact_efficiency_relative","mean"),
        median_impact_efficiency=("impact_efficiency_relative","median"),
        mean_impact_lambda2=("impact_lambda2_relative","mean"),
        median_impact_lambda2=("impact_lambda2_relative","median"),
        mean_impact_composite_z=("impact_composite_z","mean"),
        median_impact_composite_z=("impact_composite_z","median"),
        mean_degree=("degree","mean"),
        mean_strength=("strength","mean"),
    )
)
summary.to_csv(OUT/"regional_percolation_impact_summary.csv", index=False)

WORK_NPZ.unlink(missing_ok=True)
print("PASS — regional percolation impact complete.")
