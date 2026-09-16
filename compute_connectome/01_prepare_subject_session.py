#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    edge_index, ensure_dirs, load_config, load_functional_for_subject_session,
    load_matrix, qc_matrix, save_json, transform_structural, vector_upper,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--index", type=int, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)
    manifest = pd.read_csv(dirs["manifest"] / "subject_session_manifest.csv").fillna("")
    hit = manifest.loc[manifest["array_index"] == args.index]
    if len(hit) != 1:
        raise SystemExit(f"Manifest index {args.index} matched {len(hit)} rows")
    row = hit.iloc[0]
    subject, visit = str(row["subject"]), str(row["visit"])
    print(f"Preparing sub-{subject} ses-{visit}")
    n = int(cfg["n_nodes"])
    required = set(cfg.get("required_structural_layers", [cfg["primary_layer"]]))
    arrays = {}
    qc_rows = []
    for layer in cfg["matrix_layers"]:
        p = str(row.get(layer, ""))
        if not p:
            qc_rows.append({"subject": subject, "visit": visit, "layer": layer, "path": "", "qc_pass": False, "error": "missing"})
            if layer in required:
                raise FileNotFoundError(f"Required structural layer missing: {layer}")
            continue
        arr = load_matrix(Path(p), n)
        q = qc_matrix(arr, cfg, layer)
        q.update({"subject": subject, "visit": visit, "path": p, "error": ""})
        qc_rows.append(q)
        if not q["qc_pass"] and layer in required:
            raise ValueError(f"QC failed for required layer {layer}: {p} -> {q}")
        if q["qc_pass"]:
            arrays[layer] = arr
    # Functional matrix is required for final SC-FC modelling unless explicitly disabled.
    functional_error = ""
    try:
        fc_r, fc_z, fmeta = load_functional_for_subject_session(cfg, subject, visit, row)
        fq = qc_matrix(fc_z, cfg, "fc_z")
        # FC may be negative; only shape/finiteness/symmetry/diagonal matter.
        fq["qc_pass"] = bool(fq["shape_ok"] and fq["finite"] and fq["max_asymmetry"] <= float(cfg.get("symmetry_tolerance", 1e-6)) and fq["max_abs_diagonal"] <= float(cfg.get("diagonal_tolerance", 1e-10)))
        fq.update({"subject": subject, "visit": visit, "path": fmeta.get("path", ""), "error": ""})
        qc_rows.append(fq)
        if not fq["qc_pass"]:
            raise ValueError(f"Functional matrix QC failed: {fq}")
    except Exception as exc:
        functional_error = f"{type(exc).__name__}: {exc}"
        if cfg["functional"].get("require_functional", True):
            raise
        fc_r = np.full((n, n), np.nan)
        fc_z = np.full((n, n), np.nan)
        fmeta = {"source": "missing", "error": functional_error}
    outdir = dirs["subject_session"] / f"sub-{subject}" / f"ses-{visit}"
    outdir.mkdir(parents=True, exist_ok=True)
    primary = cfg["primary_layer"]
    primary_model = transform_structural(arrays[primary], cfg.get("primary_structural_transform", "none"))
    payload = {**arrays, "primary_model": primary_model, "fc_r": fc_r, "fc_z": fc_z}
    npz = outdir / f"sub-{subject}_ses-{visit}_atlas{n}_scfc_connectomes.npz"
    np.savez_compressed(npz, **payload, subject=np.array(subject), visit=np.array(visit))
    # Cohort-level wide and true-long CSVs are written centrally after all array jobs
    # complete. Avoiding 40k-column per-scan CSVs keeps each SLURM task fast and atomic.
    qc_tmp = outdir / "qc.tmp.csv"
    pd.DataFrame(qc_rows).to_csv(qc_tmp, index=False)
    qc_tmp.replace(outdir / "qc.csv")
    save_json(outdir / "provenance.json", {
        "subject": subject,
        "visit": visit,
        "structural_sources": {k: str(row.get(k, "")) for k in cfg["matrix_layers"]},
        "functional": fmeta,
        "functional_error": functional_error,
        "primary_structural_layer": primary,
        "primary_structural_transform": cfg.get("primary_structural_transform", "none"),
    })
    print(f"DONE sub-{subject} ses-{visit}: {npz}")


if __name__ == "__main__":
    main()
