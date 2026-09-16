#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common import ensure_dirs, load_config

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,required=True); args=ap.parse_args()
    cfg=load_config(args.config); dirs=ensure_dirs(cfg)
    out=Path(cfg['out_root'])/'09_structural_longitudinal'; out.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(dirs['manifest']/'subject_session_manifest.csv').fillna('')
    visits=list(cfg['visits']); n=int(cfg['n_nodes']); raw_key=str(cfg['primary_layer'])
    rows=[]
    for _,m in manifest.iterrows():
        s,v=str(m['subject']),str(m['visit'])
        p=dirs['subject_session']/f'sub-{s}'/f'ses-{v}'/f'sub-{s}_ses-{v}_atlas{n}_scfc_connectomes.npz'
        rec={'subject':s,'visit':v,'npz':str(p),'valid_structural':False}
        if p.exists():
            try:
                d=np.load(p,allow_pickle=False)
                rec['valid_structural']=(raw_key in d.files and 'primary_model' in d.files and d[raw_key].shape==(n,n) and d['primary_model'].shape==(n,n) and np.isfinite(d[raw_key]).all() and np.isfinite(d['primary_model']).all())
            except Exception as exc:
                rec['load_error']=f'{type(exc).__name__}: {exc}'
        rows.append(rec)
    index=pd.DataFrame(rows).sort_values(['subject','visit']); index.to_csv(out/'structural_subject_sessions.csv',index=False)
    valid=index[index['valid_structural']].copy(); subjects=np.array(sorted(valid['subject'].astype(str).unique()),dtype=str)
    sidx={s:i for i,s in enumerate(subjects)}; vidx={v:i for i,v in enumerate(visits)}
    raw=np.full((len(subjects),len(visits),n,n),np.nan); model=np.full_like(raw,np.nan); presence=np.zeros((len(subjects),len(visits)),bool)
    for _,r in valid.iterrows():
        s,v=str(r['subject']),str(r['visit'])
        if v not in vidx: continue
        d=np.load(Path(r['npz']),allow_pickle=False); i,j=sidx[s],vidx[v]
        raw[i,j]=d[raw_key]; model[i,j]=d['primary_model']; presence[i,j]=True
    np.savez_compressed(out/'structural_longitudinal_all.npz',structural_raw=raw,structural_model=model,presence=presence,subjects=subjects,visits=np.array(visits,dtype=str))
    im={v:visits.index(v) for v in visits}
    masks={
      'baseline_M000':presence[:,im['M000']],
      'delta01_M000_M016':presence[:,im['M000']] & presence[:,im['M016']],
      'delta12_M016_M032':presence[:,im['M016']] & presence[:,im['M032']],
      'crosslag_complete3':presence[:,im['M000']] & presence[:,im['M016']] & presence[:,im['M032']],
    }
    counts=[]
    comp=pd.DataFrame({'subject':subjects})
    for v in visits: comp[f'has_{v}']=presence[:,im[v]]
    for name,mask in masks.items():
        pd.DataFrame({'subject':subjects[mask]}).to_csv(out/f'cohort_{name}.csv',index=False); counts.append({'cohort':name,'n_subjects':int(mask.sum())})
    comp['complete_3wave']=masks['crosslag_complete3']; comp.to_csv(out/'structural_completeness.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'cohort_counts.csv',index=False)
    bmask=masks['baseline_M000']; base_raw=raw[bmask,im['M000']]; base_model=model[bmask,im['M000']]
    ii,jj=np.triu_indices(n,1); eps=float(cfg.get('reliability',{}).get('presence_epsilon',0.0)); prevalence=np.mean(base_raw[:,ii,jj]>eps,axis=0)
    thr=float(cfg.get('reliability',{}).get('primary_prevalence_threshold',0.5)); pmask=prevalence>=thr
    ref_raw=np.nanmean(base_raw,axis=0); ref_model=np.nanmean(base_model,axis=0); np.fill_diagonal(ref_raw,0); np.fill_diagonal(ref_model,0)
    np.savez_compressed(out/'structural_reference_baseline.npz',prevalence=prevalence,primary_mask=pmask,edge_i=ii,edge_j=jj,reference_raw=ref_raw,reference_model=ref_model,baseline_subjects=subjects[bmask],primary_threshold=np.array(thr))
    for name,v0,v1 in [('M000_to_M016','M000','M016'),('M016_to_M032','M016','M032')]:
        keep=presence[:,im[v0]] & presence[:,im[v1]]
        np.savez_compressed(out/f'structural_{name}.npz',subjects=subjects[keep],visit0=np.array(v0),visit1=np.array(v1),raw0=raw[keep,im[v0]],raw1=raw[keep,im[v1]],model0=model[keep,im[v0]],model1=model[keep,im[v1]],delta_raw=raw[keep,im[v1]]-raw[keep,im[v0]],delta_model=model[keep,im[v1]]-model[keep,im[v0]])
    c=masks['crosslag_complete3']
    np.savez_compressed(out/'structural_complete3.npz',subjects=subjects[c],visits=np.array(visits,dtype=str),structural_raw=raw[c],structural_model=model[c])
    print(index.groupby('visit')['valid_structural'].agg(['sum','count']).to_string()); print(); print(pd.DataFrame(counts).to_string(index=False)); print(f'Baseline structural reliability N={int(bmask.sum())}'); print(f'Reliable edges @ {thr:.2f}: {int(pmask.sum())}/{len(pmask)}'); print(f'Wrote {out}')
if __name__=='__main__': main()
