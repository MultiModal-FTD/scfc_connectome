#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from common import edge_index, ensure_dirs, load_config


def write_subject_session_tables(cfg, dirs, prepared_rows, e):
    """Write requested one-row-per-subject/session wide CSV and true edge-long CSV.

    Files are generated directly from completed NPZs, so interrupted per-scan CSV writes
    can never corrupt the cohort-level table.
    """
    layers = list(cfg["matrix_layers"].keys())
    keys = layers + ["primary_model", "fc_z"]
    pairs = e["pair"].astype(str).tolist()
    wide_path = dirs["tables"] / "subject_session_connectomes_wide.csv.gz"
    long_path = dirs["tables"] / "subject_session_connectomes_edge_long.csv.gz"
    wide_tmp = wide_path.with_name(wide_path.name + ".tmp")
    long_tmp = long_path.with_name(long_path.name + ".tmp")
    # explicit gzip.open because *.tmp does not carry a .gz suffix
    with gzip.open(wide_tmp, "wt", newline="") as wf, gzip.open(long_tmp, "wt", newline="") as lf:
        ww = csv.writer(wf)
        lw = csv.writer(lf)
        wide_header = ["subject", "visit"] + [f"{k}__{p}" for k in keys for p in pairs]
        long_header = ["subject", "visit", "edge_id", "roi_i", "roi_j", "pair"] + keys
        ww.writerow(wide_header)
        lw.writerow(long_header)
        for rec in prepared_rows:
            s, v, npz = rec["subject"], rec["visit"], Path(rec["npz"])
            d = np.load(npz, allow_pickle=False)
            vectors = {}
            for k in keys:
                if k in d.files:
                    vectors[k] = d[k][e["i"].to_numpy(), e["j"].to_numpy()]
                else:
                    vectors[k] = np.full(len(e), np.nan)
            ww.writerow([s, v] + [x for k in keys for x in vectors[k]])
            for idx in range(len(e)):
                lw.writerow([
                    s, v, int(e.iloc[idx]["edge_id"]), e.iloc[idx]["roi_i"], e.iloc[idx]["roi_j"], e.iloc[idx]["pair"],
                    *[vectors[k][idx] for k in keys]
                ])
    wide_tmp.replace(wide_path)
    long_tmp.replace(long_path)
    return wide_path, long_path


def write_change_tables(cfg, dirs, subjects, intervals, vec, e, keys):
    pairs = e["pair"].astype(str).tolist()
    wide_path = dirs["tables"] / "subject_interval_changes_wide.csv.gz"
    long_path = dirs["tables"] / "subject_interval_changes_edge_long.csv.gz"
    wide_tmp = wide_path.with_name(wide_path.name + ".tmp")
    long_tmp = long_path.with_name(long_path.name + ".tmp")
    with gzip.open(wide_tmp, "wt", newline="") as wf, gzip.open(long_tmp, "wt", newline="") as lf:
        ww=csv.writer(wf); lw=csv.writer(lf)
        ww.writerow(["subject","interval"] + [f"delta_{k}__{p}" for k in keys for p in pairs])
        lw.writerow(["subject","interval","edge_id","roi_i","roi_j","pair"] + [f"delta_{k}" for k in keys])
        for si,subject in enumerate(subjects):
            for ti,interval in enumerate(intervals):
                ww.writerow([subject,interval]+[x for k in keys for x in vec[k][si,ti]])
                for ei in range(len(e)):
                    lw.writerow([subject,interval,int(e.iloc[ei]["edge_id"]),e.iloc[ei]["roi_i"],e.iloc[ei]["roi_j"],e.iloc[ei]["pair"],*[vec[k][si,ti,ei] for k in keys]])
    wide_tmp.replace(wide_path); long_tmp.replace(long_path)


def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True); args=ap.parse_args()
    cfg=load_config(args.config); dirs=ensure_dirs(cfg)
    manifest=pd.read_csv(dirs["manifest"] / "subject_session_manifest.csv").fillna("")
    visits=list(cfg["visits"]); layers=list(cfg["matrix_layers"].keys()); n=int(cfg["n_nodes"])
    e=edge_index(cfg); ii=e["i"].to_numpy(); jj=e["j"].to_numpy(); keys=layers+["primary_model","fc_z"]
    records=[]
    for _,m in manifest.iterrows():
        s,v=str(m["subject"]),str(m["visit"])
        p=dirs["subject_session"] / f"sub-{s}" / f"ses-{v}" / f"sub-{s}_ses-{v}_atlas{n}_scfc_connectomes.npz"
        rec={"subject":s,"visit":v,"prepared":False,"npz":str(p),"has_fc":False}
        if p.exists():
            try:
                d=np.load(p,allow_pickle=False)
                rec["prepared"]=True
                for layer in layers: rec[f"has_{layer}"]=layer in d.files and np.isfinite(d[layer]).all()
                rec["has_fc"]="fc_z" in d.files and np.isfinite(d["fc_z"]).all()
            except Exception as exc:
                rec["load_error"]=f"{type(exc).__name__}: {exc}"
        records.append(rec)
    index=pd.DataFrame(records).sort_values(["subject","visit"])
    index.to_csv(dirs["aggregate"] / "prepared_subject_sessions.csv",index=False)
    # Full exported subject-session tables retain every structurally
    # prepared session. Sessions with unavailable/failed functional QC
    # contain FC NaNs but retain their structural connectomes.
    prepared_all=[r for r in records if r.get("prepared")]
    wide_path,_=write_subject_session_tables(cfg,dirs,prepared_all,e)

    # SC-FC modelling uses only sessions with valid functional connectivity.
    valid=index.loc[index["prepared"] & index["has_fc"]].copy()
    subjects=sorted(valid["subject"].astype(str).unique()); sidx={s:i for i,s in enumerate(subjects)}; vidx={v:i for i,v in enumerate(visits)}
    arrays={k:np.full((len(subjects),len(visits),n,n),np.nan,dtype=np.float64) for k in keys}; presence=np.zeros((len(subjects),len(visits)),bool)
    for _,r in valid.iterrows():
        s,v=str(r["subject"]),str(r["visit"])
        if v not in vidx: continue
        d=np.load(Path(r["npz"]),allow_pickle=False); i,j=sidx[s],vidx[v]
        for k in keys:
            if k in d.files: arrays[k][i,j]=d[k]
        presence[i,j]=np.isfinite(arrays["primary_model"][i,j]).all() and np.isfinite(arrays["fc_z"][i,j]).all()
    np.savez_compressed(dirs["aggregate"] / "scfc_longitudinal_all.npz",**arrays,presence=presence,subjects=np.asarray(subjects,str),visits=np.asarray(visits,str),edge_i=ii,edge_j=jj,edge_pair=e["pair"].astype(str).to_numpy())
    complete=presence.all(axis=1); csubjects=np.asarray(subjects,str)[complete]
    np.savez_compressed(dirs["aggregate"] / "scfc_longitudinal_complete3.npz",**{k:a[complete] for k,a in arrays.items()},subjects=csubjects,visits=np.asarray(visits,str),edge_i=ii,edge_j=jj,edge_pair=e["pair"].astype(str).to_numpy())
    comp=pd.DataFrame({"subject":subjects})
    for j,v in enumerate(visits): comp[f"has_{v}"]=presence[:,j]
    comp["complete_3wave"]=complete; comp.to_csv(dirs["aggregate"] / "longitudinal_completeness.csv",index=False)
    d=np.load(dirs["aggregate"] / "scfc_longitudinal_complete3.npz",allow_pickle=False); vlist=d["visits"].astype(str).tolist(); needed=["M000","M016","M032"]
    if all(v in vlist for v in needed):
        im={v:vlist.index(v) for v in vlist}; changes={}
        for k in keys:
            arr=d[k]; changes[k]=np.stack([arr[:,im["M016"]]-arr[:,im["M000"]],arr[:,im["M032"]]-arr[:,im["M016"]]],axis=1)
        intervals=np.asarray(["M000_to_M016","M016_to_M032"],str)
        np.savez_compressed(dirs["changes"] / "scfc_change_matrices_complete3.npz",**changes,subjects=d["subjects"],intervals=intervals,edge_i=ii,edge_j=jj,edge_pair=e["pair"].astype(str).to_numpy())
        vec={k:arr[:,:,ii,jj] for k,arr in changes.items()}
        np.savez_compressed(dirs["changes"] / "scfc_change_vectors_complete3.npz",**vec,subjects=d["subjects"],intervals=intervals,edge_i=ii,edge_j=jj,edge_pair=e["pair"].astype(str).to_numpy())
        write_change_tables(cfg,dirs,d["subjects"].astype(str),intervals.astype(str),vec,e,keys)
    print(f"Prepared structural subject-sessions: {len(prepared_all)}/{len(records)}")
    print(f"Model-ready SC+FC subject-sessions: {len(valid)}/{len(records)}")
    print(f"Complete 3-wave SC+FC subjects: {int(complete.sum())}/{len(subjects)}")
    print(f"Requested subject/session wide table: {wide_path}")

if __name__=="__main__": main()
