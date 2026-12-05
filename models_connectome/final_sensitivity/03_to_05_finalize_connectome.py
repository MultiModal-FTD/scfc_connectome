#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil

import pandas as pd

BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

ROOT = (
    BASE
    / "derivatives/connectomes/15_spatiotemporal_phenotype"
)

SENS = (
    BASE
    / "derivatives/connectomes/final_sensitivity"
)

CODE = (
    BASE
    / "code/connectome/final_sensitivity"
)

COMP = (
    SENS
    / "comparison/04_connectome_sensitivity_concordance.csv"
)

REPORT = (
    SENS
    / "comparison/04_connectome_sensitivity_report.json"
)

if not COMP.exists():
    raise RuntimeError(
        f"Missing sensitivity comparison: {COMP}"
    )

if not REPORT.exists():
    raise RuntimeError(
        f"Missing sensitivity report: {REPORT}"
    )

con = pd.read_csv(
    COMP
)

report = json.loads(
    REPORT.read_text()
)

if (
    report.get("status")
    != "PASS_CONNECTOME_FINAL_SENSITIVITY"
):
    raise RuntimeError(
        "Step 2 did not pass."
    )

# ============================================================
# STEP 3 — paper-ready package
# ============================================================

PAPER = (
    SENS
    / "paper_ready"
)

PAPER.mkdir(
    parents=True,
    exist_ok=True
)

required = {
    "primary_regional_model.csv":
        ROOT
        / "models/38_regional_multimodal_group_time.csv",

    "primary_regional_long.csv":
        ROOT
        / "multimodal/37c_regional_multimodal_long.csv",

    "connectome_sensitivity_concordance.csv":
        COMP,

    "connectome_sensitivity_report.json":
        REPORT,

    "visit_specific_scfc_model.csv":
        SENS
        / "visit_specific_scfc/models/"
          "38_regional_multimodal_group_time.csv",

    "raw_sift2_strength_model.csv":
        SENS
        / "raw_strength/models/"
          "38_regional_multimodal_group_time.csv",
}

for new_name, source in required.items():

    if not source.exists():
        raise RuntimeError(
            f"Missing package source: {source}"
        )

    shutil.copy2(
        source,
        PAPER / new_name
    )

# Discover finalized supporting products by exact filename.
support_names = [
    "00_FROZEN_multimodal_longitudinal_cohort.csv",
    "04_frozen_cohort_audit.csv",
    "12_structural_edge_nbs_summary.csv",
    "24_group_visit_graph_summary.csv",
    "21_global_graph_metrics.csv",
    "22_rich_club_curves.csv",
    "percolation_group_summary.csv",
    "percolation_vs_random.csv",
]

support_manifest = []

for name in support_names:

    matches = sorted(
        (
            BASE
            / "derivatives"
        ).rglob(name)
    )

    if not matches:
        support_manifest.append({
            "filename": name,
            "status": "NOT_FOUND",
            "source": "",
        })
        continue

    for k, src in enumerate(matches, 1):

        dst_name = (
            name
            if len(matches) == 1
            else
            f"{k:02d}_{name}"
        )

        shutil.copy2(
            src,
            PAPER / dst_name
        )

        support_manifest.append({
            "filename":
                name,

            "status":
                "COPIED",

            "source":
                str(src),

            "package_name":
                dst_name,
        })

pd.DataFrame(
    support_manifest
).to_csv(
    PAPER
    / "supporting_file_manifest.csv",
    index=False
)

# ============================================================
# STEP 4 — exact manuscript-ready text
# ============================================================

def pct(x):
    return f"{100 * float(x):.1f}%"

all_rows = con[
    con["contrast"]
    == "ALL"
].set_index(
    "analysis_family"
)

scfc_key = (
    "SCFC_fixed_M000_vs_visit_specific_neighborhood"
)

strength_key = (
    "regional_strength_log1p_SIFT2_vs_raw_SIFT2"
)

s = all_rows.loc[
    scfc_key
]

w = all_rows.loc[
    strength_key
]

methods = f"""# Connectome sensitivity analyses — manuscript update

## Supplementary Methods

Two targeted robustness analyses were performed after the primary longitudinal connectome analysis had been frozen. First, SC–FC coupling was recomputed using a visit-specific structural neighbourhood (SC > 0 at the corresponding visit) instead of the primary fixed M000 structural neighbourhood. Within the selected edge set, coupling remained defined as the Spearman correlation between log1p(SIFT2) structural weights and Fisher-z functional connectivity, followed by Fisher transformation. Second, regional structural strength was recomputed as the sum of raw SIFT2 weights rather than the primary sum of log1p(SIFT2) weights.

For both sensitivity analyses, the primary longitudinal inferential model was preserved exactly: outcome ~ group × visit + baseline age + sex, with a subject-specific random intercept. Prespecified contrasts comprised C9orf72-control differences at M000, M016 and M032 and group differences in longitudinal change for M000–M016, M016–M032 and M000–M032. Benjamini-Hochberg FDR correction was applied separately across 116 regions for each outcome and contrast.

Agreement with the primary analysis was quantified using Pearson and Spearman correlations between standardized regional effect maps, effect-direction agreement, top-20 absolute-effect overlap, and FDR-significance agreement.

## Supplementary Results

Changing the SC–FC coupling definition from a fixed M000 structural neighbourhood to a visit-specific structural neighbourhood yielded an overall Pearson correlation of {s['pearson_standardized_beta']:.3f} and Spearman correlation of {s['spearman_standardized_beta']:.3f} across standardized regional contrast estimates. Effect direction agreed for {pct(s['sign_agreement'])} of comparable estimates, and FDR-significance status agreed for {pct(s['fdr_significance_agreement'])}.

Changing regional structural strength from log1p(SIFT2) to raw SIFT2 yielded an overall Pearson correlation of {w['pearson_standardized_beta']:.3f} and Spearman correlation of {w['spearman_standardized_beta']:.3f} across standardized regional contrast estimates. Effect direction agreed for {pct(w['sign_agreement'])} of estimates, with {pct(w['fdr_significance_agreement'])} agreement in FDR-significance status.

The complete contrast-specific robustness results are provided in `connectome_sensitivity_concordance.csv`.
"""

(
    PAPER
    / "CONNECTOME_SENSITIVITY_MANUSCRIPT_TEXT.md"
).write_text(
    methods
)

# ============================================================
# STEP 5 — immutable freeze + hashes
# ============================================================

STAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

SNAP = (
    BASE
    / "code/connectome/run_snapshots"
    / f"{STAMP}_FINAL_CONNECTOME_SENSITIVITY"
)

SNAP.mkdir(
    parents=True,
    exist_ok=False
)

# Sensitivity code
for p in sorted(
    CODE.glob("*")
):
    if p.is_file():
        shutil.copy2(
            p,
            SNAP / p.name
        )

# Canonical primary scripts
primary_scripts = [
    BASE
    / "code/connectome/connectome_modelling/"
      "18_build_multimodal_longitudinal.py",

    BASE
    / "code/connectome/connectome_modelling/"
      "19_model_regional_trajectories.py",
]

for p in primary_scripts:
    if p.exists():
        shutil.copy2(
            p,
            SNAP
            / (
                "PRIMARY_"
                + p.name
            )
        )

# Final small outputs
for p in [
    COMP,
    REPORT,
    PAPER
    / "supporting_file_manifest.csv",
    PAPER
    / "CONNECTOME_SENSITIVITY_MANUSCRIPT_TEXT.md",
]:
    shutil.copy2(
        p,
        SNAP / p.name
    )


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


hash_rows = []

for p in sorted(
    SNAP.iterdir()
):
    if not p.is_file():
        continue

    hash_rows.append({
        "file":
            p.name,

        "sha256":
            sha256(p),

        "bytes":
            p.stat().st_size,
    })

pd.DataFrame(
    hash_rows
).to_csv(
    SNAP
    / "SHA256_FINAL_FREEZE.csv",
    index=False
)

# Paper-package hashes
paper_hashes = []

for p in sorted(
    PAPER.iterdir()
):
    if not p.is_file():
        continue

    paper_hashes.append({
        "file":
            p.name,

        "sha256":
            sha256(p),

        "bytes":
            p.stat().st_size,
    })

pd.DataFrame(
    paper_hashes
).to_csv(
    PAPER
    / "SHA256_PAPER_READY.csv",
    index=False
)

final_report = {
    "status":
        "PASS_FINAL_CONNECTOME_SENSITIVITY_FREEZE",

    "completed_steps": [
        "Step 2: connectome robustness",
        "Step 3: paper-ready results package",
        "Step 4: manuscript-ready sensitivity text",
        "Step 5: immutable reproducibility freeze",
    ],

    "sensitivity_report":
        str(REPORT),

    "paper_ready":
        str(PAPER),

    "snapshot":
        str(SNAP),

    "snapshot_hashes":
        str(
            SNAP
            / "SHA256_FINAL_FREEZE.csv"
        ),

    "paper_hashes":
        str(
            PAPER
            / "SHA256_PAPER_READY.csv"
        ),
}

(
    SENS
    / "FINAL_CONNECTOME_SENSITIVITY_REPORT.json"
).write_text(
    json.dumps(
        final_report,
        indent=2
    )
    + "\n"
)

(
    SENS
    / "FINAL_CONNECTOME_SENSITIVITY_COMPLETE"
).write_text(
    "PASS_FINAL_CONNECTOME_SENSITIVITY_FREEZE\n"
)

print(
    json.dumps(
        final_report,
        indent=2
    )
)

print()
print(
    "PASS — Steps 3, 4 and 5 complete."
)
