#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import (
    pearsonr,
    spearmanr,
)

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

OUT = SENS / "comparison"
OUT.mkdir(
    parents=True,
    exist_ok=True
)

PRIMARY = (
    ROOT
    / "models/38_regional_multimodal_group_time.csv"
)

SCFC = (
    SENS
    / "visit_specific_scfc/models/"
      "38_regional_multimodal_group_time.csv"
)

RAW = (
    SENS
    / "raw_strength/models/"
      "38_regional_multimodal_group_time.csv"
)

p = pd.read_csv(PRIMARY)
s = pd.read_csv(SCFC)
r = pd.read_csv(RAW)

primary_scfc = p[
    p["outcome"]
    == "scfc_coupling_z"
].copy()

primary_strength = p[
    p["outcome"]
    == "sc_strength_log"
].copy()

alt_scfc = s[
    s["outcome"]
    == "scfc_coupling_z"
].copy()

alt_strength = r[
    r["outcome"]
    == "sc_strength_raw"
].copy()

keys = [
    "contrast",
    "region_id",
]

rows = []


def bool_series(x):
    if x.dtype == bool:
        return x

    return (
        x.astype(str)
        .str.lower()
        .isin([
            "true",
            "1",
            "yes",
        ])
    )


def compare(
    family,
    primary,
    alternative
):

    a = primary.merge(
        alternative,
        on=keys,
        how="inner",
        suffixes=(
            "_primary",
            "_alternative",
        ),
        validate="one_to_one",
    )

    if len(a) != 116 * 6:
        raise RuntimeError(
            f"{family}: unexpected merged rows "
            f"{len(a)}"
        )

    for contrast in (
        list(
            sorted(
                a["contrast"].unique()
            )
        )
        + ["ALL"]
    ):

        if contrast == "ALL":
            d = a.copy()
        else:
            d = a[
                a["contrast"]
                == contrast
            ].copy()

        x = pd.to_numeric(
            d[
                "estimate_HC_M000_SD_primary"
            ],
            errors="coerce",
        ).to_numpy(float)

        y = pd.to_numeric(
            d[
                "estimate_HC_M000_SD_alternative"
            ],
            errors="coerce",
        ).to_numpy(float)

        valid = (
            np.isfinite(x)
            & np.isfinite(y)
        )

        xv = x[valid]
        yv = y[valid]

        if len(xv) < 3:
            pr = np.nan
            sr = np.nan
        else:
            pr = pearsonr(
                xv,
                yv
            ).statistic

            sr = spearmanr(
                xv,
                yv
            ).statistic

        sign = (
            float(
                np.mean(
                    np.sign(xv)
                    == np.sign(yv)
                )
            )
            if len(xv)
            else np.nan
        )

        p_sig = bool_series(
            d.loc[
                valid,
                "fdr_significant_primary"
            ]
        ).to_numpy()

        a_sig = bool_series(
            d.loc[
                valid,
                "fdr_significant_alternative"
            ]
        ).to_numpy()

        sig_agree = (
            float(
                np.mean(
                    p_sig
                    == a_sig
                )
            )
            if len(p_sig)
            else np.nan
        )

        # Top-20 overlap by absolute standardized effect.
        if len(xv) >= 20:

            order_x = np.argsort(
                np.abs(xv)
            )[-20:]

            order_y = np.argsort(
                np.abs(yv)
            )[-20:]

            overlap = (
                len(
                    set(order_x)
                    & set(order_y)
                )
                / 20
            )

        else:
            overlap = np.nan

        rows.append({
            "analysis_family":
                family,

            "contrast":
                contrast,

            "n_pairs":
                int(valid.sum()),

            "pearson_standardized_beta":
                pr,

            "spearman_standardized_beta":
                sr,

            "sign_agreement":
                sign,

            "fdr_significance_agreement":
                sig_agree,

            "top20_abs_effect_overlap":
                overlap,

            "n_primary_fdr_significant":
                int(
                    p_sig.sum()
                ),

            "n_alternative_fdr_significant":
                int(
                    a_sig.sum()
                ),
        })


compare(
    "SCFC_fixed_M000_vs_visit_specific_neighborhood",
    primary_scfc,
    alt_scfc,
)

compare(
    "regional_strength_log1p_SIFT2_vs_raw_SIFT2",
    primary_strength,
    alt_strength,
)

out = pd.DataFrame(
    rows
)

out.to_csv(
    OUT
    / "04_connectome_sensitivity_concordance.csv",
    index=False
)

all_rows = out[
    out["contrast"]
    == "ALL"
].copy()

report = {
    "status":
        "PASS_CONNECTOME_FINAL_SENSITIVITY",

    "analyses": {
        row[
            "analysis_family"
        ]: {
            "n_pairs":
                int(
                    row["n_pairs"]
                ),

            "pearson":
                float(
                    row[
                        "pearson_standardized_beta"
                    ]
                ),

            "spearman":
                float(
                    row[
                        "spearman_standardized_beta"
                    ]
                ),

            "sign_agreement":
                float(
                    row[
                        "sign_agreement"
                    ]
                ),

            "fdr_significance_agreement":
                float(
                    row[
                        "fdr_significance_agreement"
                    ]
                ),
        }
        for _, row
        in all_rows.iterrows()
    }
}

(
    OUT
    / "04_connectome_sensitivity_report.json"
).write_text(
    json.dumps(
        report,
        indent=2
    )
    + "\n"
)

print(
    out.to_string(
        index=False
    )
)

print()
print(
    json.dumps(
        report,
        indent=2
    )
)

print()
print(
    "PASS — Step 2 connectome sensitivity comparison complete."
)
