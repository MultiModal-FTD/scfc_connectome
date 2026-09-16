#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from common import load_config

def comps(B):
  n=B.shape[0]; seen=np.zeros(n,bool); sizes=[]
  for st in range(n):
    if seen[st]: continue
    q=[st]; seen[st]=True; z=0
    while q:
      u=q.pop(); z+=1
      for v in np.where(B[u])[0]:
        if not seen[v]: seen[v]=True; q.append(int(v))
    sizes.append(z)
  return sizes

def lambda2(W):
  W=np.asarray(W,float).copy(); np.fill_diagonal(W,0); d=W.sum(1); good=d>0
  if good.sum()<2: return 0.0
  inv=np.zeros_like(d); inv[good]=1/np.sqrt(d[good]); L=np.eye(len(d))-(inv[:,None]*W*inv[None,:]); vals=np.linalg.eigvalsh((L+L.T)/2); vals=np.sort(np.real(vals)); return float(vals[1]) if len(vals)>1 else 0.0

def fixed_mask(ref,q):
  n=ref.shape[0]; ii,jj=np.triu_indices(n,1); w=ref[ii,jj]; m=max(1,int(round(q*len(w)))); order=np.argsort(w)[::-1]; keep=np.zeros(len(w),bool); keep[order[:m]]=True; M=np.zeros((n,n),bool); M[ii[keep],jj[keep]]=True; M|=M.T; return M

def main():
  ap=argparse.ArgumentParser(); ap.add_argument('--config',type=Path,required=True); ap.add_argument('--densities',default='0.10,0.20,0.30,0.40,0.50'); args=ap.parse_args(); cfg=load_config(args.config)
  root=Path(cfg['out_root']); src=root/'09_structural_longitudinal'; out=root/'12_percolation'; out.mkdir(parents=True,exist_ok=True)
  d=np.load(src/'structural_longitudinal_all.npz',allow_pickle=False); ref=np.load(src/'structural_reference_baseline.npz',allow_pickle=False); raw=d['structural_raw']; presence=d['presence'].astype(bool); subjects=d['subjects'].astype(str); visits=d['visits'].astype(str); n=int(cfg['n_nodes']); ii,jj=np.triu_indices(n,1); qs=[float(x) for x in args.densities.split(',')]; masks={q:fixed_mask(ref['reference_raw'],q) for q in qs}
  rows=[]
  for si,s in enumerate(subjects):
    for ti,v in enumerate(visits):
      if not presence[si,ti]: continue
      A=raw[si,ti]; B=A>0; np.fill_diagonal(B,False); c=comps(B); rows.append({'subject':s,'visit':v,'backbone':'raw_nonzero','target_density':np.nan,'observed_density':float(np.mean(A[ii,jj]>0)),'giant_component_fraction':max(c)/n,'n_components':len(c),'lambda2_norm':lambda2(A)})
      for q,M in masks.items():
        W=np.where(M,A,0); c=comps(W>0); possible=int(M[ii,jj].sum()); present=int((W[ii,jj]>0).sum()); rows.append({'subject':s,'visit':v,'backbone':f'fixed_baseline_top_{int(q*100)}pct','target_density':q,'observed_density':present/len(ii),'backbone_edge_survival':present/max(possible,1),'giant_component_fraction':max(c)/n,'n_components':len(c),'lambda2_norm':lambda2(W)})
  df=pd.DataFrame(rows); df.to_csv(out/'backbone_diagnostics.csv',index=False); summary=(df.groupby(['visit','backbone'],dropna=False).agg(n=('subject','nunique'),mean_density=('observed_density','mean'),mean_giant=('giant_component_fraction','mean'),mean_components=('n_components','mean'),mean_lambda2=('lambda2_norm','mean')).reset_index()); summary.to_csv(out/'backbone_diagnostics_summary.csv',index=False); print(summary.to_string(index=False)); print('\nNo percolation density is selected automatically. Review diagnostics first.'); print(f'Wrote {out}')
if __name__=='__main__': main()
