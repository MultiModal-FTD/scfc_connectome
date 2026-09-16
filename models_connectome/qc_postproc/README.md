# PREVDEMALS Paris post-processing QC

Output is fixed to:

`/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/qc/postproc_check`

The package creates one montage per flagged subject-session and longitudinal contact sheets.

## Panels

A. DWI / mean b0  
B. Atlas116 over DWI  
C. T1 over DWI: uses an existing registered T1 when present; otherwise derives it from the existing `from-dwi_to-T1_0GenericAffine.mat` transform and the native T1  
D. tract-density image from the 5M iFOD2-ACT `.tck`: uses `tckmap` when available and otherwise creates a QC-only sampled TDI directly in Python  
E. SIFT2 connectome heatmap  
F. numerical/source summary

`qc_image_index.csv` contains the exact source files chosen by the script and blank `manual_qc` / `manual_notes` columns for review.

The script never excludes data automatically. Derived T1 and sampled TDI images are QC-only and are not used in any scientific analysis.

## Install on HPC

Put this folder at:

`/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/connectome_modelling/qc_postproc`

Then:

```bash
cd /network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/connectome_modelling/qc_postproc
mkdir -p /network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/qc/postproc_check
sbatch postproc_qc.slurm
```

## Check status

```bash
squeue -u "$USER" | grep POSTPROC_QC
```

After completion:

```bash
OUT=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/qc/postproc_check
find "$OUT" -maxdepth 2 -type f | sort
cat "$OUT"/postproc_qc_*.err
```

## Review principle

Low density at M032 is not automatically failure in an FTD cohort. Exclude only when the image-level QC demonstrates a technical problem. The primary subjects are shown at all three visits so that implausible recovery can be distinguished from progressive disease.
