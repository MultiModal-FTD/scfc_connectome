#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import ensure_dirs, functional_candidates, load_config, structural_file_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)
    rows = structural_file_map(cfg)
    out = []
    required = list(cfg.get("required_structural_layers", [cfg["primary_layer"]]))
    for (subject, visit), row in sorted(rows.items()):
        fc = functional_candidates(cfg, subject, visit)
        rec = dict(row)
        for layer in cfg["matrix_layers"]:
            rec.setdefault(layer, "")
        rec["required_structural_present"] = all(bool(rec.get(k, "")) for k in required)
        rec["fc_files"] = ";".join(str(p) for p in fc["fc_files"])
        rec["timeseries_files"] = ";".join(str(p) for p in fc["timeseries_files"])
        rec["bold_files"] = ";".join(str(p) for p in fc["bold_files"])
        rec["n_fc_files"] = len(fc["fc_files"])
        rec["n_timeseries_files"] = len(fc["timeseries_files"])
        rec["n_bold_files"] = len(fc["bold_files"])
        rec["has_functional_candidate"] = any([fc["fc_files"], fc["timeseries_files"], fc["bold_files"]])
        out.append(rec)
    df = pd.DataFrame(out)
    if df.empty:
        raise SystemExit(f"No structural connectomes discovered under {cfg['dwi_root']}")
    df = df.sort_values(["subject", "visit"]).reset_index(drop=True)
    df.insert(0, "array_index", range(len(df)))
    path = dirs["manifest"] / "subject_session_manifest.csv"
    df.to_csv(path, index=False)
    print(f"Wrote {path}")
    print(f"Subject-sessions: {len(df)}")
    print(f"Required structural present: {int(df['required_structural_present'].sum())}/{len(df)}")
    print(f"Functional candidate present: {int(df['has_functional_candidate'].sum())}/{len(df)}")
    if cfg["functional"].get("require_functional", True):
        missing = df.loc[df["required_structural_present"] & ~df["has_functional_candidate"]]
        if len(missing):
            miss = dirs["manifest"] / "missing_functional_subject_sessions.csv"
            missing.to_csv(miss, index=False)
            print(f"WARNING: {len(missing)} structurally valid rows have no functional candidate; see {miss}")


if __name__ == "__main__":
    main()
