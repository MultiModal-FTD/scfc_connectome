# Regional percolation × cascade integration

This package is the next structural-network stage after the existing
`09_structural_longitudinal`, `10_regional_failure`, `11_cascade`, and
`12_percolation` analyses.

## Purpose

It converts the global percolation result into a regional longitudinal model:

**prior regional damage + prior network exposure + regional percolation
vulnerability + baseline topology → later structural damage**

The model then defines candidate **integrated network resilience** as:

`predicted later damage - observed later damage`

Positive values therefore mean **less structural deterioration than expected**
given exposure, prior damage, topology, and percolation vulnerability.

This is a residual statistical phenotype. It should not be described as proven
biological compensation.

## Cohort

No subjects are manually excluded in this version.

The analysis cohort is the intersection of:
- the complete three-wave structural cohort;
- subjects represented in `cascade_exposure_long.csv`.

For the current data this should be 70 subjects × 116 regions.

## Regional percolation vulnerability

The package reconstructs the fixed baseline-reference structural backbone from
all available M000 scans. Topology is summarized at 10%, 20%, and 30% density.

The expensive single-node leave-one-out regional impact calculation is performed
at **20% density**, matching the primary density used for the existing random-null
percolation analysis.

For each node, the package measures the relative change after deleting that node
in:
- weighted global efficiency;
- algebraic connectivity (lambda2);
- giant-component fraction.

Each impact metric is z-scored within subject/visit across the 116 nodes and an
equal-weight descriptive composite is generated. The individual metrics remain
available and are fitted as sensitivity models.

## Integrated GAMM

Primary model:

`damage12_signed ~ s(exposure01_loo_signed) +
                   s(prior_self_damage01_signed) +
                   s(impact_composite_z_M016) +
                   ti(exposure01_loo_signed, impact_composite_z_M016) +
                   s(log1p_baseline_strength_raw) +
                   s(subject, bs="re") +
                   s(node, bs="re")`

Sensitivity models replace the composite with efficiency impact or lambda2
impact separately.

## Outputs

Written to:

`derivatives/connectomes/13_regional_percolation_cascade/`

Core outputs:
- `regional_topology_all_densities.csv.gz`
- `regional_percolation_impact_primary20.csv.gz`
- `regional_percolation_impact_summary.csv`
- `integrated_subject_node_table.csv.gz`
- `regional_transition_summary.csv`
- `models/integrated_primary_model_summary.txt`
- `models/integrated_network_resilience.csv`
- `models/model_comparison.csv`
- `regional_transition_resilience_final.csv`
- `top25_percolation_vulnerable_regions.csv`
- `top25_resilient_regions.csv`
- `top25_late_damage_regions.csv`
- `figures/*.png` (300 DPI)
- `QC_REPORT.txt`

## Run

Install the directory at:

`$BASE/code/connectome/connectome_modelling/regional_percolation_cascade`

Then:

```bash
cd /network/iss/levy/migliaccio/multiscale/data/paris_01/code/connectome/connectome_modelling/regional_percolation_cascade
sbatch run_all.slurm
```

The Slurm job is called `REGION_FAIL`.

## Interpretation safeguards

- No causal propagation claim is made by this package.
- Percolation vulnerability is a graph-theoretical sensitivity measure.
- Exposure is a network-weighted prior-damage measure, not direct evidence of
  biological transmission.
- Positive residual resilience means less damage than predicted by this model;
  it is a candidate resilience phenotype, not proof of active compensation.
- The current version intentionally retains all subjects. Final publication
  models can later be rerun after multimodal QC decisions are locked.
