# FTD longitudinal SC–FC modelling pipeline

This package starts from the **already generated DWI structural connectomes** and processed resting-state fMRI, builds matched 116-node subject/session SC and FC matrices, constructs longitudinal change connectomes, applies a reliability mask, runs Mišić-style two-block PLS on baseline/concurrent/cross-lag SC–FC relations, projects all visits onto fixed baseline latent axes, and fits GAMMs for longitudinal structure–function coupling/residual resilience.

## Output logic

1. `00_manifest/subject_session_manifest.csv` — one row per subject/session.
2. `01_subject_session/sub-*/ses-*/*.npz` — raw SC layers + transformed primary SC + FC r/z matrices.
3. `07_tables/subject_session_connectomes_wide.csv.gz` — **one row per subject/session**, with every upper-triangle node pair as a named column for every SC layer and FC-z.
4. `07_tables/subject_session_connectomes_edge_long.csv.gz` — true edge-long form: subject, visit, edge/node pair, SC layers, FC-z.
5. `05_changes/scfc_change_vectors_complete3.npz` plus wide/edge-long interval CSVs — M000→M016 and M016→M032 changes.
6. `04_reliability/` — baseline edge prevalence and primary/sensitivity masks.
7. `06_pls/{baseline,delta01,delta12,crosslag01_to_12}/` — PLS singular values, permutation p-values, subject scores, saliences and bootstrap ratios.
8. `08_gamm/fixed_axis_scores_long.csv` — baseline latent axes projected identically onto M000/M016/M032.
9. `08_gamm/models/structure_function_residuals.csv` — observed minus expected FC latent score, candidate resilience/vulnerability residual.

## The four PLS models

- `baseline`: SC(M000) ↔ FC(M000)
- `delta01`: ΔSC(M000→M016) ↔ ΔFC(M000→M016)
- `delta12`: ΔSC(M016→M032) ↔ ΔFC(M016→M032)
- `crosslag01_to_12`: ΔSC(M000→M016) ↔ ΔFC(M016→M032)

The PLS implementation uses an exact low-rank SVD and never materializes the 6670×6670 cross-covariance matrix.

## Functional input modes

`functional.source` can be `auto`, `precomputed`, `timeseries`, or `bold`.

- `precomputed`: a single 116×116 FC CSV per subject/session.
- `timeseries`: a single ROI-timeseries TSV/CSV with 116 numeric columns.
- `bold`: fMRIPrep `desc-preproc_bold.nii.gz`; the script extracts the custom 116-node atlas using Nilearn, applies configurable confound regression and FD censoring, computes Pearson FC and Fisher-z transforms, and Fisher-z averages multiple runs.
- `auto`: tries those modes in the order above.

## Run on SPHPC

Place this directory at:

`/network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome`

Then:

```bash
cd /network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome
bash submit_pipeline.sh
```

The subject/session stage is a SLURM array because fMRI extraction is naturally independent per scan. Aggregation and longitudinal differencing run only after all subject/session jobs finish. The four PLS analyses then run as a second array. Fixed-axis projection and GAMMs run after all PLS jobs complete.

## Important statistical conventions

- Primary structural layer: SIFT2; model transform defaults to `log1p` and raw SIFT2 is retained.
- FA, MD, streamline count and mean length are preserved in all subject-level tables.
- Functional edges remain signed and are Fisher-z transformed; absolute FC is **not** the primary representation.
- Reliability mask is defined from SIFT2 edge prevalence at M000, default ≥50%; 25/50/75/90% masks are exported for sensitivity analysis.
- PLS variables are edge-wise standardized across subjects within each analysis.
- Change PLS uses one row per subject, so permutation units remain subjects.
- Cross-lag PLS explicitly tests earlier ΔSC against later ΔFC.
- Baseline PLS axes are frozen and projected to all visits before the GAMM; this avoids comparing independently rotating latent axes longitudinally.
- The GAMM residual `FC_observed - FC_expected(SC,time)` is a candidate structure–function resilience/vulnerability measure, not proof of compensation.

## November 2026 methodological sensitivity analyses

The final sensitivity workflow is located in:

`models_connectome/final_sensitivity/`

| Step | Analytical component |
|---|---|
| 02 | Alternative connectome construction |
| 02 | Visit-specific structure-function coupling |
| 02 | Raw structural strength modelling |
| 02 | Comparison of methodological variants |
| 03-05 | Final sensitivity aggregation and reporting |

The workflow includes Python analysis scripts,
SLURM submission scripts and a chained launcher:

`models_connectome/final_sensitivity/launch_steps2_to5.sh`

These scripts preserve the original HPC-oriented
implementation and require the corresponding
upstream derivatives and site configuration.

## Normative biological interpretation

General normative brain annotation processing is
maintained in the separate brainmaps repository.

Connectome-specific biological inference will be
maintained within this repository when implemented.
