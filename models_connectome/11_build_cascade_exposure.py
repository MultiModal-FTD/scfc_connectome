#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common import atlas_table, load_config

def loo_neighbor_damage(D,i,j):
    vals=np.delete(D[j],[j,i]); return float(np.mean(vals)),float(np.mean(np.maximum(vals,0)))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,required=True); args=ap.parse_args(); cfg=load_config(args.config)
    root=Path(cfg['out_root']); src=root/'09_structural_longitudinal'; out=root/'11_cascade'; out.mkdir(parents=True,exist_ok=True)
    d=np.load(src/'structural_complete3.npz',allow_pickle=False); subjects=d['subjects'].astype(str); visits=d['visits'].astype(str).tolist(); raw=d['structural_raw']; model=d['structural_model']; atlas=atlas_table(cfg); n=int(cfg['n_nodes']); im={v:visits.index(v) for v in visits}
    rows=[]
    for si,s in enumerate(subjects):
      A0r=raw[si,im['M000']]; A0=model[si,im['M000']]; A1=model[si,im['M016']]; A2=model[si,im['M032']]; D01=A0-A1; D12=A1-A2
      for i in range(n):
        w=A0r[i].copy(); w[i]=0; neigh=np.where(w>0)[0]; ds=[]; dp=[]; ww=[]
        for j in neigh:
          a,b=loo_neighbor_damage(D01,i,j); ds.append(a); dp.append(b); ww.append(w[j])
        ww=np.asarray(ww,float); exp_s=float(np.average(ds,weights=ww)) if ww.size and ww.sum()>0 else np.nan; exp_p=float(np.average(dp,weights=ww)) if ww.size and ww.sum()>0 else np.nan
        own01=np.delete(D01[i],[i]); out12=np.delete(D12[i],[i])
        rows.append({'subject':s,'node':i,'roi':atlas.loc[i,'label'],'log1p_baseline_strength_raw':float(np.log1p(max(A0r[i].sum(),0.0))),'prior_self_damage01_signed':float(np.mean(own01)),'prior_self_damage01_positive':float(np.mean(np.maximum(own01,0))),'exposure01_loo_signed':exp_s,'exposure01_loo_positive':exp_p,'damage12_signed':float(np.mean(out12)),'damage12_positive':float(np.mean(np.maximum(out12,0))),'n_baseline_neighbors':int(len(neigh))})
    df=pd.DataFrame(rows); df.to_csv(out/'cascade_exposure_long.csv',index=False)
    print(f'Complete-3 structural subjects: {len(subjects)}'); print(f'Cascade rows: {len(df)} = subjects x {n} nodes'); print('Exposure uses leave-one-edge-out neighbour damage to avoid reusing the target edge.'); print(f'Wrote {out}')
if __name__=='__main__': main()
