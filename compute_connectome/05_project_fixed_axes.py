#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common import ensure_dirs, load_config


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True); args=ap.parse_args(); cfg=load_config(args.config); dirs=ensure_dirs(cfg)
    base=np.load(dirs["pls"] / "baseline" / "model.npz",allow_pickle=False)
    d=np.load(dirs["aggregate"] / "scfc_longitudinal_all.npz",allow_pickle=False)
    ii,jj=d["edge_i"],d["edge_j"]; smask=base["structural_mask"].astype(bool); xvar=base["xvar"].astype(bool); yvar=base["yvar"].astype(bool)
    U,V=base["U"],base["V"]; xmean,xsd=base["xmean"],base["xsd"]; ymean,ysd=base["ymean"],base["ysd"]
    rows=[]
    months=cfg.get("visit_months",{})
    for si,s in enumerate(d["subjects"].astype(str)):
        for ti,v in enumerate(d["visits"].astype(str)):
            x=d["primary_model"][si,ti][ii,jj][smask]
            y=d["fc_z"][si,ti][ii,jj]

            # scfc_longitudinal_all contains NaNs for unavailable/QC-failed
            # visits. Project only genuinely valid matched SC+FC sessions.
            if not (
                np.isfinite(x).all()
                and np.isfinite(y).all()
            ):
                continue

            xz=(x[xvar]-xmean[xvar])/xsd[xvar]; yz=(y[yvar]-ymean[yvar])/ysd[yvar]
            xs=xz@U; ys=yz@V
            r={"subject":s,"visit":v,"month":months.get(v,np.nan)}
            for k in range(U.shape[1]): r[f"sc_lv{k+1}"]=xs[k]; r[f"fc_lv{k+1}"]=ys[k]
            rows.append(r)
    out=pd.DataFrame(rows)
    meta_path=cfg.get("metadata_csv")
    if meta_path:
        meta=pd.read_csv(meta_path)
        out=out.merge(meta,left_on=["subject","visit"],right_on=[cfg.get("metadata_subject_column","subject"),cfg.get("metadata_visit_column","visit")],how="left")
    out.to_csv(dirs["gamm"] / "fixed_axis_scores_long.csv",index=False)
    print(f"Wrote {dirs['gamm'] / 'fixed_axis_scores_long.csv'}")

if __name__=="__main__": main()
