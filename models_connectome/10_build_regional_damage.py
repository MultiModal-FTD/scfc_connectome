#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common import atlas_table, load_config

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,required=True); args=ap.parse_args(); cfg=load_config(args.config)
    root=Path(cfg['out_root']); src=root/'09_structural_longitudinal'; out=root/'10_regional_failure'; out.mkdir(parents=True,exist_ok=True)
    d=np.load(src/'structural_longitudinal_all.npz',allow_pickle=False); subjects=d['subjects'].astype(str); visits=d['visits'].astype(str).tolist(); raw=d['structural_raw']; model=d['structural_model']; presence=d['presence'].astype(bool); atlas=atlas_table(cfg); n=int(cfg['n_nodes'])
    rows=[]
    for si,s in enumerate(subjects):
      for ti,v in enumerate(visits):
        if not presence[si,ti]: continue
        Araw,Amod=raw[si,ti],model[si,ti]
        for i in range(n):
          rows.append({'subject':s,'visit':v,'node':i,'roi':atlas.loc[i,'label'],'strength_raw':float(Araw[i].sum()),'log1p_strength_raw':float(np.log1p(max(Araw[i].sum(),0.0))),'strength_model':float(Amod[i].sum()),'mean_incident_model':float(Amod[i].sum()/(n-1)),'degree_raw':int((Araw[i]>0).sum())})
    long=pd.DataFrame(rows); long.to_csv(out/'regional_metrics_long.csv',index=False)
    changes=[]
    for name in ['M000_to_M016','M016_to_M032']:
      p=np.load(src/f'structural_{name}.npz',allow_pickle=False); ss=p['subjects'].astype(str); er=p['raw0']-p['raw1']; em=p['model0']-p['model1']
      for si,s in enumerate(ss):
        for i in range(n):
          changes.append({'subject':s,'interval':name,'node':i,'roi':atlas.loc[i,'label'],'damage_strength_raw':float(er[si,i].sum()),'damage_strength_model':float(em[si,i].sum()),'mean_edge_damage_model':float(em[si,i].sum()/(n-1)),'mean_positive_edge_damage_model':float(np.maximum(em[si,i],0).sum()/(n-1)),'proportion_edges_declining_model':float(np.mean(em[si,i]>0))})
    ch=pd.DataFrame(changes); ch.to_csv(out/'regional_changes_long.csv',index=False)
    print('regional_metrics_long.csv:',long.shape); print('regional_changes_long.csv:',ch.shape); print('Damage sign convention: positive = structural loss.'); print(f'Wrote {out}')
if __name__=='__main__': main()
