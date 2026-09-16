#!/usr/bin/env python3
"""
PREVDEMALS Paris structural-connectome post-processing QC.

Creates:
  derivatives/qc/postproc_check/
      qc_image_index.csv
      session_montages/
      longitudinal/
      tdi_cache/

Each flagged subject/session gets a 6-panel montage:
  A mean/representative b0
  B 116-node atlas over b0
  C registered T1 over b0 (if discoverable)
  D tract-density image over b0 (if tckmap is available)
  E SIFT2 connectome heatmap
  F numerical + source-path summary

No session is excluded automatically.
"""

from __future__ import annotations
import argparse
import csv
import math
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.io import loadmat
from scipy.ndimage import affine_transform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nibabel.processing import resample_from_to

BASE = Path("/network/iss/levy/migliaccio/multiscale/data/paris_01")
DWI_ROOT = BASE / "derivatives" / "preproc" / "dwi"
RAW_ROOT = BASE / "raw"
CONN_ROOT = BASE / "derivatives" / "connectomes"
OUT_ROOT = BASE / "derivatives" / "qc" / "postproc_check"

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST = SCRIPT_DIR / "qc_review_manifest.csv"

N_ROI = 116
IU = np.triu_indices(N_ROI, 1)


def uniq(paths):
    out, seen = [], set()
    for p in paths:
        try:
            q = p.resolve()
        except Exception:
            q = Path(p)
        if q.exists() and q not in seen:
            seen.add(q)
            out.append(q)
    return out


def gather(root: Path, patterns):
    if not root.exists():
        return []
    out = []
    for pat in patterns:
        try:
            out.extend(p for p in root.glob(pat) if p.is_file())
        except Exception:
            pass
    return uniq(out)


def score_path(path: Path, positive=(), negative=()):
    s = str(path).lower()
    score = 0
    for token, weight in positive:
        if token.lower() in s:
            score += weight
    for token, weight in negative:
        if token.lower() in s:
            score -= weight
    return score


def choose(paths, positive=(), negative=()):
    if not paths:
        return None
    return sorted(
        paths,
        key=lambda p: (score_path(p, positive, negative), -len(str(p))),
        reverse=True,
    )[0]


def load_canonical(path):
    return nib.as_closest_canonical(nib.load(str(path)))


def norm01(a):
    a = np.asarray(a, float)
    good = a[np.isfinite(a)]
    if len(good) == 0:
        return np.zeros_like(a)
    pos = good[good > 0]
    base = pos if len(pos) else good
    lo, hi = np.percentile(base, [2, 98])
    if not np.isfinite(hi) or hi <= lo:
        lo, hi = np.nanmin(good), np.nanmax(good)
    if hi <= lo:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def brain_center(vol):
    a = np.asarray(vol, float)
    finite = np.isfinite(a)
    vals = a[finite]
    if len(vals) == 0:
        return tuple(int(s // 2) for s in a.shape[:3])
    pos = vals[vals > 0]
    if len(pos):
        thr = np.percentile(pos, 35)
        mask = finite & (a >= thr)
    else:
        mask = finite
    xyz = np.argwhere(mask)
    if len(xyz) == 0:
        return tuple(int(s // 2) for s in a.shape[:3])
    return tuple(int(x) for x in np.median(xyz, axis=0))


def sl(vol, axis, idx):
    if axis == 0:
        x = vol[idx, :, :]
    elif axis == 1:
        x = vol[:, idx, :]
    else:
        x = vol[:, :, idx]
    return np.asarray(x).T


def resample_overlay(img, target, order=0):
    try:
        return resample_from_to(img, target, order=order)
    except Exception:
        return None


def find_b0(posteddy: Path):
    p = choose(
        gather(posteddy, [
            "**/*mean*b0*.nii*", "**/*b0*mean*.nii*", "**/*b0*.nii*"
        ]),
        positive=(("mean", 6), ("b0", 6), ("posteddy", 2)),
        negative=(("mask", 12), ("atlas", 12)),
    )
    if p is not None:
        try:
            img = load_canonical(p)
            dat = np.asanyarray(img.dataobj)
            if dat.ndim == 4:
                dat = np.nanmean(dat, axis=3)
                img = nib.Nifti1Image(dat.astype(np.float32), img.affine)
            return img, p, "b0"
        except Exception:
            pass

    dwi = choose(
        gather(posteddy, ["**/*dwi*.nii*", "**/*eddy*.nii*", "**/*preproc*.nii*"]),
        positive=(("dwi", 6), ("eddy", 3), ("preproc", 2)),
        negative=(("mask", 12), ("atlas", 12), ("t1", 12)),
    )
    if dwi is None:
        return None, None, "missing"

    img = load_canonical(dwi)
    dat = np.asanyarray(img.dataobj)
    if dat.ndim == 3:
        return img, dwi, "3d_dwi"

    bval = choose(
        gather(posteddy, ["**/*.bval", "**/*.bvals", "**/*bval*.txt"]),
        positive=(("bval", 5),),
    )
    if bval is not None:
        try:
            b = np.loadtxt(bval).reshape(-1)
            if len(b) == dat.shape[3]:
                idx = np.where(b < 100)[0]
                if len(idx):
                    mean_b0 = np.nanmean(dat[..., idx], axis=3)
                    return (
                        nib.Nifti1Image(mean_b0.astype(np.float32), img.affine),
                        dwi,
                        f"derived_b0:{bval}",
                    )
        except Exception:
            pass

    # Visual fallback only.
    return (
        nib.Nifti1Image(dat[..., 0].astype(np.float32), img.affine),
        dwi,
        "first_volume_fallback",
    )


def find_atlas(posteddy: Path):
    candidates = gather(posteddy, [
        "**/*atlas116*.nii*",
        "**/*schaefer*116*.nii*",
        "**/*schaefer*tian*.nii*",
        "**/*tian*schaefer*.nii*",
        "**/*atlas*.nii*",
    ])
    return choose(
        candidates,
        positive=(("atlas116", 15), ("schaefer", 8), ("tian", 8),
                  ("dwi", 5), ("posteddy", 2)),
        negative=(("mni", 4), ("template", 3)),
    )


def find_registered_t1(session_root: Path, posteddy: Path):
    """Find an already-resampled T1 in DWI space, if the DWI pipeline wrote one."""
    candidates = gather(posteddy, [
        "**/*T1*to*DWI*.nii*", "**/*T1*to*dwi*.nii*",
        "**/*space-DWI*T1*.nii*", "**/*space-dwi*T1*.nii*",
        "**/*T1*in*DWI*.nii*", "**/*t1*in*dwi*.nii*",
        "**/*T1*reg*.nii*", "**/*t1*reg*.nii*",
    ])
    candidates += gather(session_root, [
        "**/*T1*to*DWI*.nii*", "**/*T1*to*dwi*.nii*",
        "**/*space-DWI*T1*.nii*", "**/*space-dwi*T1*.nii*",
        "**/*T1*in*DWI*.nii*", "**/*t1*in*dwi*.nii*",
        "**/*T1*reg*.nii*", "**/*t1*reg*.nii*",
    ])
    return choose(
        uniq(candidates),
        positive=(("space-dwi", 15), ("to-dwi", 15), ("todwi", 12),
                  ("in-dwi", 12), ("registered", 8), ("reg", 5),
                  ("posteddy", 3)),
        negative=(("atlas", 15), ("mask", 10), ("seg", 8)),
    )


def find_native_t1(subject: str, visit: str):
    """Find the native/preprocessed T1 used for registration."""
    roots = [
        RAW_ROOT / f"sub-{subject}" / f"ses-{visit}" / "anat",
        BASE / "derivatives" / "preproc" / "fmriprep" / "sessionwise" / f"ses-{visit}" / f"sub-{subject}" / "anat",
        BASE / "derivatives" / "preproc" / "fmriprep" / f"sub-{subject}" / f"ses-{visit}" / "anat",
    ]
    candidates = []
    for root in roots:
        candidates += gather(root, [
            "**/*desc-preproc*T1w.nii*", "**/*T1w.nii*", "**/*T1*.nii*"
        ])
    return choose(
        uniq(candidates),
        positive=(("desc-preproc", 10), ("t1w", 8), (f"ses-{visit}".lower(), 5)),
        negative=(("mask", 15), ("dseg", 12), ("probseg", 12),
                  ("aseg", 10), ("parc", 10)),
    )


def find_dwi_to_t1_affine(posteddy: Path, subject: str, visit: str):
    exact = posteddy / "reg" / (
        f"sub-{subject}_ses-{visit}_from-dwi_to-T1_0GenericAffine.mat"
    )
    if exact.exists():
        return exact
    return choose(
        gather(posteddy / "reg", [
            "**/*from-dwi*to-T1*Affine*.mat",
            "**/*from-dwi*to-T1*.mat",
            "**/*dwi*to*T1*.mat",
        ]),
        positive=(("from-dwi", 12), ("to-t1", 12), ("genericaffine", 8)),
        negative=(("mni", 10),),
    )


def _itk_affine_lps(path: Path):
    """Return 4x4 ITK affine in LPS physical coordinates."""
    params = fixed = None
    try:
        d = loadmat(str(path))
        keys = [k for k in d if "AffineTransform" in k]
        if keys:
            params = np.asarray(d[keys[0]], dtype=float).reshape(-1)
        for k in ("fixed", "FixedParameters"):
            if k in d:
                fixed = np.asarray(d[k], dtype=float).reshape(-1)
                break
    except Exception:
        pass

    if params is None:
        # ITK text-transform fallback.
        try:
            for line in path.read_text(errors="ignore").splitlines():
                if line.startswith("Parameters:"):
                    params = np.fromstring(line.split(":", 1)[1], sep=" ")
                elif line.startswith("FixedParameters:"):
                    fixed = np.fromstring(line.split(":", 1)[1], sep=" ")
        except Exception:
            pass

    if params is None or len(params) < 12:
        raise ValueError(f"Could not parse ITK affine: {path}")
    if fixed is None or len(fixed) < 3:
        fixed = np.zeros(3, dtype=float)

    M = np.asarray(params[:9], float).reshape(3, 3)
    t = np.asarray(params[9:12], float)
    c = np.asarray(fixed[:3], float)

    T = np.eye(4, dtype=float)
    T[:3, :3] = M
    # ITK affine: y = M (x-c) + c + t
    T[:3, 3] = t + c - M @ c
    return T


def derive_t1_in_dwi(native_t1: Path, dwi_to_t1_mat: Path,
                     b0_img, out_path: Path):
    """Resample native T1 onto the DWI grid using the existing ANTs affine.

    The stored transform is named dwi->T1, which is exactly the mapping
    required from each output DWI location to the corresponding input T1
    location during resampling.
    """
    if out_path.exists():
        return out_path, "cached_derived"
    try:
        t1_img = load_canonical(native_t1)
        T_lps = _itk_affine_lps(dwi_to_t1_mat)

        # ITK/ANTs physical coordinates are LPS; nibabel affines are RAS+.
        F = np.diag([-1.0, -1.0, 1.0, 1.0])
        T_ras = F @ T_lps @ F

        # scipy affine_transform requires output voxel -> input voxel mapping.
        vox_map = np.linalg.inv(t1_img.affine) @ T_ras @ b0_img.affine
        dat = np.asanyarray(t1_img.dataobj, dtype=np.float32)
        if dat.ndim > 3:
            dat = dat[..., 0]
        out = affine_transform(
            dat,
            matrix=vox_map[:3, :3],
            offset=vox_map[:3, 3],
            output_shape=b0_img.shape[:3],
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(out.astype(np.float32), b0_img.affine), out_path)
        return out_path, "derived_from_dwi_to_T1_affine"
    except Exception as e:
        return None, "derive_failed:" + repr(e)


def find_or_derive_t1(subject: str, visit: str, session_root: Path,
                      posteddy: Path, b0_img):
    existing = find_registered_t1(session_root, posteddy)
    if existing is not None:
        return existing, "existing_registered"
    if b0_img is None:
        return None, "no_b0"

    native = find_native_t1(subject, visit)
    xfm = find_dwi_to_t1_affine(posteddy, subject, visit)
    if native is None:
        return None, "native_T1_not_found"
    if xfm is None:
        return None, "dwi_to_T1_affine_not_found"

    cache = OUT_ROOT / "t1_dwi_cache" / f"sub-{subject}_ses-{visit}_T1_in_DWI.nii.gz"
    return derive_t1_in_dwi(native, xfm, b0_img, cache)

def find_tck(posteddy: Path, subject: str, visit: str):
    exact = posteddy / "tractography" / (
        f"sub-{subject}_ses-{visit}_desc-iFOD2_ACT_5000000streamlines.tck"
    )
    if exact.exists():
        return exact
    return choose(
        gather(posteddy, ["**/*.tck"]),
        positive=(("5000000", 8), ("ifod2", 6), ("act", 5),
                  ("tractography", 3)),
    )


def find_connectome_csv(posteddy: Path):
    croot = posteddy / "connectome"
    candidates = gather(croot if croot.exists() else posteddy, [
        "**/*sift2*connectome*.csv",
        "**/*connectome*sift2*.csv",
        "**/*sift2*.csv",
        "**/*connectome*.csv",
    ])
    return choose(
        candidates,
        positive=(("sift2", 12), ("connectome", 6)),
        negative=(("assignment", 12), ("meanfa", 6), ("meanmd", 6),
                  ("length", 6), ("count", 3)),
    )


def load_connectome(path: Path):
    # MRtrix tck2connectome CSVs are commonly comma-delimited.
    trials = [
        dict(delimiter=","),
        dict(delimiter=None),
    ]
    for kw in trials:
        try:
            a = np.loadtxt(path, **kw)
            if a.shape == (N_ROI, N_ROI):
                return np.asarray(a, float)
        except Exception:
            pass

    # Last chance through pandas.
    for sep in [",", r"\s+"]:
        try:
            a = pd.read_csv(path, header=None, sep=sep, engine="python").values
            if a.shape == (N_ROI, N_ROI):
                return a.astype(float)
        except Exception:
            pass
    return None


def matrix_metrics(A):
    if A is None:
        return {
            "density": np.nan, "n_edges": np.nan, "total_weight": np.nan,
            "median_nonzero_weight": np.nan, "n_zero_degree_nodes": np.nan,
        }
    e = A[IU]
    nz = np.isfinite(e) & (e > 0)
    degree = np.sum(np.nan_to_num(A, nan=0.0) > 0, axis=1)
    return {
        "density": float(nz.mean()),
        "n_edges": int(nz.sum()),
        "total_weight": float(np.nansum(e)),
        "median_nonzero_weight": float(np.nanmedian(e[nz])) if nz.any() else np.nan,
        "n_zero_degree_nodes": int(np.sum(degree == 0)),
    }


def _python_tdi(tck: Path, template_img, out_path: Path,
                max_streamlines=75000, point_stride=2):
    """Fast visual TDI fallback using the first random tractography streamlines.

    The tractography was seeded probabilistically, so the first 75k tracks are
    sufficient for gross coverage/QC without reading all 5 million tracks.
    This image is QC-only and is never used analytically.
    """
    try:
        inv_aff = np.linalg.inv(template_img.affine)
        shape = tuple(int(x) for x in template_img.shape[:3])
        acc = np.zeros(shape, dtype=np.float32)
        obj = nib.streamlines.load(str(tck), lazy_load=True)
        n = 0
        for streamline in obj.tractogram.streamlines:
            pts = np.asarray(streamline, dtype=float)
            if pts.ndim != 2 or pts.shape[0] == 0:
                continue
            pts = pts[::point_stride]
            ijk = np.rint(nib.affines.apply_affine(inv_aff, pts)).astype(np.int32)
            good = (
                (ijk[:, 0] >= 0) & (ijk[:, 0] < shape[0]) &
                (ijk[:, 1] >= 0) & (ijk[:, 1] < shape[1]) &
                (ijk[:, 2] >= 0) & (ijk[:, 2] < shape[2])
            )
            ijk = ijk[good]
            if len(ijk):
                # Unique voxels per streamline approximates track-density rather
                # than over-counting repeated points inside a voxel.
                ijk = np.unique(ijk, axis=0)
                np.add.at(acc, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1)
            n += 1
            if n >= max_streamlines:
                break
        if n == 0 or not np.any(acc > 0):
            return None, "python_tdi_empty"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(acc, template_img.affine), out_path)
        return out_path, f"python_tdi_{n}_streamlines"
    except Exception as e:
        return None, "python_tdi_failed:" + repr(e)


def make_tdi(tck: Path, template_path: Path, template_img, out_path: Path):
    if tck is None or template_img is None:
        return None, "missing_input"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return out_path, "cached"

    # Prefer MRtrix when available. It is exact and fast.
    exe = shutil.which("tckmap")
    if exe is not None and template_path is not None:
        cmd = [
            exe, str(tck), str(out_path),
            "-template", str(template_path),
            "-contrast", "count",
            "-precise",
            "-force",
        ]
        try:
            cp = subprocess.run(
                cmd, check=False, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True
            )
            if cp.returncode == 0 and out_path.exists():
                return out_path, "mrtrix_tckmap"
        except Exception:
            pass

    # No dependency on an MRtrix module for QC: generate a sampled TDI in Python.
    return _python_tdi(tck, template_img, out_path)

def triplanar(axs, base, center, overlay=None, kind=None, title=""):
    for ax, axis, name in zip(axs, (0,1,2), ("Sag","Cor","Ax")):
        b = sl(base, axis, center[axis])
        ax.imshow(b, cmap="gray", origin="lower", interpolation="nearest")
        if overlay is not None:
            o = sl(overlay, axis, center[axis])
            if kind == "atlas":
                m = np.ma.masked_where(o <= 0, o)
                ax.imshow(m, cmap="nipy_spectral", alpha=.36,
                          origin="lower", interpolation="nearest")
            elif kind == "t1":
                on = norm01(o)
                m = np.ma.masked_where(on <= .05, on)
                ax.imshow(m, cmap="magma", alpha=.35,
                          origin="lower", interpolation="nearest")
            elif kind == "tdi":
                m = np.ma.masked_where(o <= 0, np.log1p(o))
                ax.imshow(m, cmap="inferno", alpha=.72,
                          origin="lower", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name, fontsize=7)
    axs[1].text(.5, 1.16, title, transform=axs[1].transAxes,
                ha="center", va="bottom", fontsize=10, fontweight="bold")


def missing_panel(ax, title, text):
    ax.axis("off")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.text(.5, .5, text, ha="center", va="center", wrap=True, fontsize=9)


def make_session_montage(subject, visit, priority, reason, outdir):
    session_root = DWI_ROOT / f"sub-{subject}" / f"ses-{visit}" / "dwi"
    posteddy = session_root / "posteddy"

    b0_img, b0_path, b0_mode = find_b0(posteddy)
    atlas_path = find_atlas(posteddy)
    t1_path, t1_status = find_or_derive_t1(subject, visit, session_root, posteddy, b0_img)
    tck_path = find_tck(posteddy, subject, visit)
    conn_path = find_connectome_csv(posteddy)

    atlas_img = load_canonical(atlas_path) if atlas_path else None
    t1_img = load_canonical(t1_path) if t1_path else None
    A = load_connectome(conn_path) if conn_path else None
    metrics = matrix_metrics(A)

    tdi_path = None
    tdi_status = "not_attempted"
    if b0_img is not None and b0_path is not None and tck_path is not None:
        # tckmap requires a real image filename as template. A standalone or
        # 3-D DWI path is safest; derived b0 can still use its source DWI.
        cache = OUT_ROOT / "tdi_cache" / f"sub-{subject}_ses-{visit}_tdi.nii.gz"
        tdi_path, tdi_status = make_tdi(tck_path, Path(b0_path), b0_img, cache)

    base = np.asanyarray(b0_img.dataobj) if b0_img is not None else None
    center = brain_center(base) if base is not None else None

    atlas = None
    if b0_img is not None and atlas_img is not None:
        rr = resample_overlay(atlas_img, b0_img, order=0)
        if rr is not None:
            atlas = np.asanyarray(rr.dataobj)

    t1 = None
    if b0_img is not None and t1_img is not None:
        rr = resample_overlay(t1_img, b0_img, order=1)
        if rr is not None:
            t1 = np.asanyarray(rr.dataobj)

    tdi = None
    if b0_img is not None and tdi_path is not None:
        try:
            rr = resample_overlay(load_canonical(tdi_path), b0_img, order=1)
            if rr is not None:
                tdi = np.asanyarray(rr.dataobj)
        except Exception:
            pass

    fig = plt.figure(figsize=(18, 12), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)

    # A: b0
    if base is not None:
        sg = gs[0,0].subgridspec(1,3, wspace=.01)
        axs = [fig.add_subplot(sg[0,i]) for i in range(3)]
        triplanar(axs, base, center, title="A  DWI / mean b0")
    else:
        missing_panel(fig.add_subplot(gs[0,0]), "A  DWI / mean b0", "NOT FOUND")

    # B: atlas
    if base is not None and atlas is not None:
        sg = gs[0,1].subgridspec(1,3, wspace=.01)
        axs = [fig.add_subplot(sg[0,i]) for i in range(3)]
        triplanar(axs, base, center, atlas, "atlas", "B  Atlas116 on DWI")
    else:
        missing_panel(fig.add_subplot(gs[0,1]), "B  Atlas116 on DWI",
                      "Atlas or b0 not found")

    # C: T1
    if base is not None and t1 is not None:
        sg = gs[0,2].subgridspec(1,3, wspace=.01)
        axs = [fig.add_subplot(sg[0,i]) for i in range(3)]
        triplanar(axs, base, center, t1, "t1", "C  T1-to-DWI registration")
    else:
        missing_panel(fig.add_subplot(gs[0,2]), "C  T1-to-DWI registration",
                      f"T1-to-DWI unavailable\n{t1_status}")

    # D: tract density
    if base is not None and tdi is not None:
        sg = gs[1,0].subgridspec(1,3, wspace=.01)
        axs = [fig.add_subplot(sg[0,i]) for i in range(3)]
        triplanar(axs, base, center, tdi, "tdi", "D  Tract-density image")
    else:
        missing_panel(fig.add_subplot(gs[1,0]), "D  Tract-density image",
                      f"TDI unavailable\n{tdi_status}")

    # E: connectome
    ax = fig.add_subplot(gs[1,1])
    if A is not None:
        positive = A[np.isfinite(A) & (A > 0)]
        vmax = np.percentile(positive, 99) if len(positive) else 1
        im = ax.imshow(np.nan_to_num(A), cmap="viridis", origin="lower",
                       interpolation="nearest", vmin=0, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
        ax.set_xlabel("ROI")
        ax.set_ylabel("ROI")
    else:
        ax.text(.5,.5,"SIFT2 connectome not found/readable",
                ha="center", va="center", transform=ax.transAxes)
    ax.set_title("E  SIFT2 connectome", fontsize=10, fontweight="bold")

    # F: summary
    ax = fig.add_subplot(gs[1,2])
    ax.axis("off")
    summary = [
        f"Subject: {subject}",
        f"Visit: {visit}",
        f"Priority: {priority}",
        "",
        f"Reason: {reason}",
        "",
        f"Density: {metrics['density']:.4f}" if np.isfinite(metrics["density"]) else "Density: NA",
        f"Non-zero edges: {metrics['n_edges']}",
        f"Zero-degree ROIs: {metrics['n_zero_degree_nodes']}",
        f"Total SIFT2 weight: {metrics['total_weight']:.4g}" if np.isfinite(metrics["total_weight"]) else "Total SIFT2 weight: NA",
        f"Median non-zero weight: {metrics['median_nonzero_weight']:.4g}" if np.isfinite(metrics["median_nonzero_weight"]) else "Median non-zero weight: NA",
        "",
        f"b0 mode: {b0_mode}",
        f"T1: {t1_status}",
        f"TDI: {tdi_status}",
        "",
        "Manual review:",
        "DWI coverage / dropout / distortion",
        "T1↔DWI alignment",
        "Atlas↔DWI alignment",
        "Tract coverage",
        "Matrix blank rows / blocks",
    ]
    ax.text(0, 1, "\n".join(summary), ha="left", va="top", fontsize=9,
            family="monospace", wrap=True)

    fig.suptitle(
        f"PREVDEMALS post-processing QC — sub-{subject} / ses-{visit}",
        fontsize=15, fontweight="bold"
    )

    outdir.mkdir(parents=True, exist_ok=True)
    png = outdir / f"sub-{subject}_ses-{visit}_postproc_qc.png"
    fig.savefig(png, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return {
        "subject": subject,
        "visit": visit,
        "priority": priority,
        "reason": reason,
        "montage_png": str(png),
        "b0_source": "" if b0_path is None else str(b0_path),
        "b0_mode": b0_mode,
        "atlas_source": "" if atlas_path is None else str(atlas_path),
        "t1_source": "" if t1_path is None else str(t1_path),
        "t1_status": t1_status,
        "tck_source": "" if tck_path is None else str(tck_path),
        "tdi_source": "" if tdi_path is None else str(tdi_path),
        "tdi_status": tdi_status,
        "sift2_connectome_source": "" if conn_path is None else str(conn_path),
        **metrics,
        "manual_qc": "",
        "manual_notes": "",
    }


def make_longitudinal_contact_sheet(subject, rows, outdir):
    items = [r for r in rows if r["subject"] == subject]
    if not items:
        return None
    visit_order = {"M000":0, "M016":1, "M032":2}
    items = sorted(items, key=lambda x: visit_order.get(x["visit"],99))

    imgs = []
    for r in items:
        p = Path(r["montage_png"])
        if p.exists():
            imgs.append((r["visit"], plt.imread(p)))
    if not imgs:
        return None

    fig, axes = plt.subplots(1, len(imgs), figsize=(8*len(imgs), 7))
    if len(imgs) == 1:
        axes = [axes]
    for ax, (visit, img) in zip(axes, imgs):
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(visit, fontsize=13, fontweight="bold")
    fig.suptitle(f"sub-{subject} — longitudinal QC comparison",
                 fontsize=16, fontweight="bold")
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"sub-{subject}_longitudinal_qc.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--priority", choices=["ALL","PRIMARY","SECONDARY"], default="ALL")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "session_montages").mkdir(exist_ok=True)
    (OUT_ROOT / "longitudinal").mkdir(exist_ok=True)
    (OUT_ROOT / "tdi_cache").mkdir(exist_ok=True)
    (OUT_ROOT / "t1_dwi_cache").mkdir(exist_ok=True)

    m = pd.read_csv(args.manifest, dtype=str)
    if args.priority != "ALL":
        m = m[m["priority"] == args.priority].copy()

    rows = []
    for _, r in m.iterrows():
        subject = r["subject"]
        visit = r["visit"]
        print(f"[QC] sub-{subject} ses-{visit}", flush=True)
        try:
            row = make_session_montage(
                subject, visit, r["priority"], r["reason"],
                OUT_ROOT / "session_montages"
            )
        except Exception as e:
            warnings.warn(f"{subject} {visit}: {e!r}")
            row = {
                "subject": subject, "visit": visit,
                "priority": r["priority"], "reason": r["reason"],
                "montage_png": "", "fatal_error": repr(e),
                "manual_qc": "", "manual_notes": "",
            }
        rows.append(row)

    index = pd.DataFrame(rows)
    index.to_csv(OUT_ROOT / "qc_image_index.csv", index=False)

    # Contact sheets for subjects with >1 reviewed visit, especially PRIMARY subjects.
    for subject in sorted(index["subject"].unique()):
        make_longitudinal_contact_sheet(
            subject, rows, OUT_ROOT / "longitudinal"
        )

    print("\nDONE")
    print("Output:", OUT_ROOT)
    print("Index :", OUT_ROOT / "qc_image_index.csv")
    print("Montages:", OUT_ROOT / "session_montages")
    print("Longitudinal:", OUT_ROOT / "longitudinal")


if __name__ == "__main__":
    main()
