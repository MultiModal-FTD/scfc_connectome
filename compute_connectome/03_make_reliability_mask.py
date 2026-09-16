#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import edge_index, ensure_dirs, load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)
    path = dirs["aggregate"] / "scfc_longitudinal_all.npz"
    d = np.load(path, allow_pickle=False)
    visits = d["visits"].astype(str).tolist()
    ref = cfg["reliability"].get("reference_visit", "M000")
    if ref not in visits:
        raise ValueError(f"Reliability reference visit {ref} not found in {visits}")
    j = visits.index(ref)
    primary = cfg["primary_layer"]
    arr = d[primary][:,j]
    ii, jj = d["edge_i"], d["edge_j"]
    vec = arr[:,ii,jj]

    # Reliability is a structural property. Use every subject with a
    # finite structural connectome at the reference visit rather than
    # restricting the reference to complete 3-wave subjects.
    valid = np.isfinite(vec).all(axis=1)
    if not valid.any():
        raise ValueError(
            f"No finite structural connectomes at reliability visit {ref}"
        )
    vec = vec[valid]
    eps = float(cfg["reliability"].get("presence_epsilon", 0.0))
    prevalence = np.mean(vec > eps, axis=0)
    e = edge_index(cfg)
    out = e.copy()
    out["prevalence_reference"] = prevalence
    for thr in cfg["reliability"].get("sensitivity_thresholds", [0.5]):
        out[f"mask_ge_{thr:.2f}"] = prevalence >= float(thr)
    primary_thr = float(cfg["reliability"].get("primary_prevalence_threshold", 0.5))
    mask = prevalence >= primary_thr
    out["primary_mask"] = mask
    out.to_csv(dirs["reliability"] / "edge_reliability.csv", index=False)
    np.savez_compressed(
        dirs["reliability"] / "edge_reliability_masks.npz",
        prevalence=prevalence, primary_mask=mask, edge_i=ii, edge_j=jj,
        primary_threshold=np.array(primary_thr), reference_visit=np.array(ref),
    )
    print(f"Reliability reference: {ref}")
    print(f"Reliability reference N: {int(valid.sum())}")
    print(f"Primary threshold: {primary_thr:.2f}")
    print(f"Reliable structural edges: {int(mask.sum())}/{len(mask)}")


if __name__ == "__main__":
    main()
