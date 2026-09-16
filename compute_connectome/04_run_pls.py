#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import edge_index, ensure_dirs, load_config


def zscore_columns(a: np.ndarray):
    mean = np.nanmean(a, axis=0)
    sd = np.nanstd(a, axis=0, ddof=1)
    keep = np.isfinite(mean) & np.isfinite(sd) & (sd > 0)
    z = (a[:,keep] - mean[keep]) / sd[keep]
    return z, mean, sd, keep


def pls_svd(X: np.ndarray, Y: np.ndarray, k: int):
    # Exact SVD of X.T @ Y without materializing the huge P x Q covariance matrix.
    Ux, sx, Vtx = np.linalg.svd(X, full_matrices=False)
    Uy, sy, Vty = np.linalg.svd(Y, full_matrices=False)
    M = (sx[:,None] * (Ux.T @ Uy)) * sy[None,:]
    A, s, Bt = np.linalg.svd(M, full_matrices=False)
    k = min(k, len(s))
    U = Vtx.T @ A[:,:k]
    V = Vty.T @ Bt.T[:,:k]
    return U, s[:k], V, Ux, sx, Uy, sy


def perm_singular_values(Ux, sx, Uy, sy, perm, k):
    M = (sx[:,None] * (Ux.T @ Uy[perm])) * sy[None,:]
    return np.linalg.svd(M, compute_uv=False)[:k]


def bootstrap_weights(X, Y, obsU, obsV, k, nboot, rng):
    n, p = X.shape
    q = Y.shape[1]
    if nboot <= 0:
        return np.full_like(obsU, np.nan), np.full_like(obsV, np.nan)
    sumU = np.zeros((p,k)); sqU = np.zeros((p,k))
    sumV = np.zeros((q,k)); sqV = np.zeros((q,k))
    Gx0 = X @ X.T
    Gy0 = Y @ Y.T
    for b in range(nboot):
        idx = rng.integers(0,n,size=n)
        Xb = X[idx]; Yb = Y[idx]
        Gx = Gx0[np.ix_(idx,idx)]
        Gy = Gy0[np.ix_(idx,idx)]
        lx, Ux = np.linalg.eigh(Gx); ly, Uy = np.linalg.eigh(Gy)
        ox = np.argsort(lx)[::-1]; oy = np.argsort(ly)[::-1]
        lx, Ux = lx[ox], Ux[:,ox]; ly, Uy = ly[oy], Uy[:,oy]
        rx = lx > max(lx[0] if len(lx) else 0,1.0)*1e-12
        ry = ly > max(ly[0] if len(ly) else 0,1.0)*1e-12
        sx = np.sqrt(np.clip(lx[rx],0,None)); sy = np.sqrt(np.clip(ly[ry],0,None))
        Ux = Ux[:,rx]; Uy = Uy[:,ry]
        M = (sx[:,None]*(Ux.T@Uy))*sy[None,:]
        A, _, Bt = np.linalg.svd(M, full_matrices=False)
        kb = min(k, A.shape[1], Bt.shape[0])
        coefx = (Ux / sx[None,:]) @ A[:,:kb]
        coefy = (Uy / sy[None,:]) @ Bt.T[:,:kb]
        Ub = Xb.T @ coefx
        Vb = Yb.T @ coefy
        # Greedy component matching by max absolute correlation with observed structural saliences.
        available = list(range(kb)); order=[]
        for j in range(k):
            if not available:
                order.append(None); continue
            sims = [abs(float(np.dot(obsU[:,j], Ub[:,c]))) for c in available]
            c = available.pop(int(np.argmax(sims))); order.append(c)
        Ua = np.zeros((p,k)); Va = np.zeros((q,k))
        for j,c in enumerate(order):
            if c is None: continue
            sign = 1.0 if np.dot(obsU[:,j], Ub[:,c]) >= 0 else -1.0
            Ua[:,j] = sign*Ub[:,c]; Va[:,j] = sign*Vb[:,c]
        sumU += Ua; sqU += Ua*Ua; sumV += Va; sqV += Va*Va
    varU = np.maximum((sqU - sumU*sumU/nboot)/max(nboot-1,1),0)
    varV = np.maximum((sqV - sumV*sumV/nboot)/max(nboot-1,1),0)
    seU = np.sqrt(varU); seV = np.sqrt(varV)
    bsrU = np.divide(obsU,seU,out=np.full_like(obsU,np.nan),where=seU>0)
    bsrV = np.divide(obsV,seV,out=np.full_like(obsV,np.nan),where=seV>0)
    return bsrU, bsrV


def get_blocks(cfg, analysis):
    """
    Build each PLS analysis from the maximum appropriate valid cohort:

      baseline   : valid M000
      delta01    : valid M000 + M016
      delta12    : valid M016 + M032
      crosslag   : valid M000 + M016 + M032

    This avoids unnecessarily restricting every model to complete 3-wave
    subjects while retaining subject-level permutation units.
    """
    dirs = ensure_dirs(cfg)

    agg = np.load(
        dirs["aggregate"] / "scfc_longitudinal_all.npz",
        allow_pickle=False
    )

    visits = agg["visits"].astype(str).tolist()
    subjects_all = agg["subjects"].astype(str)
    ii, jj = agg["edge_i"], agg["edge_j"]

    primary = "primary_model"

    required = ["M000", "M016", "M032"]
    missing = [v for v in required if v not in visits]
    if missing:
        raise ValueError(
            f"Required visits missing from longitudinal object: {missing}"
        )

    im = {v: visits.index(v) for v in visits}

    def sc_at(v):
        return agg[primary][:, im[v]][:, ii, jj]

    def fc_at(v):
        return agg["fc_z"][:, im[v]][:, ii, jj]

    def valid_visit(v):
        x = sc_at(v)
        y = fc_at(v)
        return (
            np.isfinite(x).all(axis=1)
            & np.isfinite(y).all(axis=1)
        )

    v0 = valid_visit("M000")
    v1 = valid_visit("M016")
    v2 = valid_visit("M032")

    if analysis == "baseline":
        keep = v0
        X = sc_at("M000")[keep]
        Y = fc_at("M000")[keep]

    elif analysis == "delta01":
        keep = v0 & v1
        X = (
            sc_at("M016")[keep]
            - sc_at("M000")[keep]
        )
        Y = (
            fc_at("M016")[keep]
            - fc_at("M000")[keep]
        )

    elif analysis == "delta12":
        keep = v1 & v2
        X = (
            sc_at("M032")[keep]
            - sc_at("M016")[keep]
        )
        Y = (
            fc_at("M032")[keep]
            - fc_at("M016")[keep]
        )

    elif analysis == "crosslag01_to_12":
        keep = v0 & v1 & v2
        X = (
            sc_at("M016")[keep]
            - sc_at("M000")[keep]
        )
        Y = (
            fc_at("M032")[keep]
            - fc_at("M016")[keep]
        )

    else:
        raise ValueError(analysis)

    subjects = subjects_all[keep]

    if len(subjects) < 2:
        raise ValueError(
            f"{analysis}: insufficient valid subjects (N={len(subjects)})"
        )

    return subjects, X, Y


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True); ap.add_argument("--analysis",required=True)
    args=ap.parse_args(); cfg=load_config(args.config); dirs=ensure_dirs(cfg)
    if args.analysis not in cfg["pls"]["analyses"]: raise ValueError(f"Unknown analysis {args.analysis}")
    subjects,Xraw,Yraw=get_blocks(cfg,args.analysis)
    masks=np.load(dirs["reliability"] / "edge_reliability_masks.npz",allow_pickle=False)
    smask=masks["primary_mask"].astype(bool) if cfg["pls"].get("structural_mask")=="primary_reliability" else np.ones(Xraw.shape[1],bool)
    Xraw=Xraw[:,smask]
    X,xmean,xsd,xvar=zscore_columns(Xraw); Y,ymean,ysd,yvar=zscore_columns(Yraw)
    x_edge_global=np.where(smask)[0][xvar]; y_edge_global=np.where(yvar)[0]
    k=int(cfg["pls"].get("n_components",5)); U,s,V,Ux,sx,Uy,sy=pls_svd(X,Y,k); k=len(s)
    total_sq=float(np.sum((X@X.T)*(Y@Y.T)))
    explained=s*s/total_sq if total_sq>0 else np.full_like(s,np.nan)
    rng=np.random.default_rng(int(cfg["pls"].get("random_seed",20260915)))
    nperm=int(cfg["pls"].get("n_permutations",5000)); exceed=np.zeros(k,int)
    for _ in range(nperm):
        perm=rng.permutation(len(subjects)); sp=perm_singular_values(Ux,sx,Uy,sy,perm,k); exceed += sp>=s
    pvals=(exceed+1)/(nperm+1)
    nboot=int(cfg["pls"].get("n_bootstraps",500)); bsrU,bsrV=bootstrap_weights(X,Y,U,V,k,nboot,rng)
    scoresX=X@U; scoresY=Y@V
    outdir=dirs["pls"] / args.analysis; outdir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"subject":subjects}).to_csv(
        outdir/"cohort_subjects.csv",
        index=False
    )
    print(f"{args.analysis}: N={len(subjects)}")
    summary=pd.DataFrame({
        "lv":np.arange(1,k+1),
        "n_subjects":np.repeat(len(subjects),k),
        "singular_value":s,
        "covariance_fraction":explained,
        "permutation_p":pvals
    })
    summary.to_csv(outdir/"summary.csv",index=False)
    score=pd.DataFrame({"subject":subjects})
    for j in range(k): score[f"sc_lv{j+1}"]=scoresX[:,j]; score[f"fc_lv{j+1}"]=scoresY[:,j]
    score.to_csv(outdir/"scores.csv",index=False)
    e=edge_index(cfg).set_index("edge_id")
    sw=e.loc[x_edge_global].reset_index()[["edge_id","i","j","roi_i","roi_j","pair"]]
    fw=e.loc[y_edge_global].reset_index()[["edge_id","i","j","roi_i","roi_j","pair"]]
    for j in range(k): sw[f"weight_lv{j+1}"]=U[:,j]; sw[f"bsr_lv{j+1}"]=bsrU[:,j]; fw[f"weight_lv{j+1}"]=V[:,j]; fw[f"bsr_lv{j+1}"]=bsrV[:,j]
    sw.to_csv(outdir/"structural_saliences.csv.gz",index=False,compression="gzip"); fw.to_csv(outdir/"functional_saliences.csv.gz",index=False,compression="gzip")
    np.savez_compressed(outdir/"model.npz",U=U,V=V,s=s,xmean=xmean,xsd=xsd,xvar=xvar,ymean=ymean,ysd=ysd,yvar=yvar,structural_mask=smask,x_edge_global=x_edge_global,y_edge_global=y_edge_global,subjects=subjects)
    print(summary.to_string(index=False)); print(f"Saved {outdir}")

if __name__=="__main__": main()
