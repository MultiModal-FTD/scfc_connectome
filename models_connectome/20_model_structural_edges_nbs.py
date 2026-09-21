#!/usr/bin/env python3

from pathlib import Path
import os
import re
import warnings

import numpy as np
import pandas as pd

from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import t as tdist
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ============================================================
# Configuration
# ============================================================

BASE = Path(
    "/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

MM = (
    BASE
    / "derivatives/connectomes/15_spatiotemporal_phenotype/multimodal"
)

STATIC = (
    BASE
    / "derivatives/connectomes/15_spatiotemporal_phenotype/inputs/02_subject_static.csv"
)

EDGE_ROOT = (
    BASE
    / "derivatives/connectomes/14_edge_spatiotemporal"
)

MODEL_DIR = EDGE_ROOT / "models"
NBS_DIR = EDGE_ROOT / "nbs"
VECTOR_DIR = EDGE_ROOT / "spatial_vectors"
QC_DIR = EDGE_ROOT / "qc"

for d in [
    MODEL_DIR,
    NBS_DIR,
    VECTOR_DIR,
    QC_DIR,
]:
    d.mkdir(
        parents=True,
        exist_ok=True
    )

ARRAY_FILE = (
    MM
    / "37_multimodal_edge_arrays.npz"
)

SUBJECT_FILE = (
    MM
    / "37a_subject_order.csv"
)

EDGE_LOOKUP_FILE = (
    MM
    / "37b_edge_lookup.csv"
)

# Final manuscript run:
#   export N_PERM=5000
#
# Can temporarily use e.g. N_PERM=250 for code testing.
N_PERM = int(
    os.environ.get(
        "N_PERM",
        "5000"
    )
)

SEED = 20260921

NROI = 116
VISITS = [
    "M000",
    "M016",
    "M032",
]

# Primary + sensitivity thresholds.
# Same permutations are reused for all thresholds.
NBS_THRESHOLDS = [
    2.5,
    3.0,
    3.5,
]

PRIMARY_THRESHOLD = 3.0

CONTRASTS = {
    "C9-HC_M000":
        ("M000", None),

    "DiD_M000-M016":
        ("M016", "M000"),

    "DiD_M000-M032":
        ("M032", "M000"),
}

FIGURE_STAGE = {
    "C9-HC_M000":
        "M000",

    "DiD_M000-M016":
        "M000-M016",

    "DiD_M000-M032":
        "M000-M032",
}


# ============================================================
# Utilities
# ============================================================

def canon(x):

    if pd.isna(x):
        return np.nan

    return re.sub(
        r"[^A-Z0-9]",
        "",
        re.sub(
            r"^SUB[-_]?",
            "",
            str(x).strip().upper()
        )
    )


def find_col(
    df,
    candidates,
    label
):

    for c in candidates:

        if c in df.columns:
            return c

    raise RuntimeError(
        f"Could not find {label}. "
        f"Tried {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


# ============================================================
# Connected-component helpers
#
# We run positive and negative NBS separately, while the
# permutation maximum is taken across BOTH signs.
#
# Thus the resulting p-value is two-sided FWE controlled.
# ============================================================

def components_from_mask(
    mask,
    edge_i,
    edge_j
):

    """
    Find connected supra-threshold edge components.

    Returns list of arrays containing EDGE INDICES.
    """

    idx = np.flatnonzero(mask)

    if len(idx) == 0:
        return []

    ii = edge_i[idx]
    jj = edge_j[idx]

    rows = np.concatenate([
        ii,
        jj
    ])

    cols = np.concatenate([
        jj,
        ii
    ])

    data = np.ones(
        len(rows),
        dtype=np.int8
    )

    A = sparse.coo_matrix(
        (
            data,
            (rows, cols)
        ),
        shape=(NROI, NROI)
    ).tocsr()

    _, labels = connected_components(
        A,
        directed=False,
        return_labels=True
    )

    edge_labels = labels[ii]

    comps = []

    for lab in np.unique(
        edge_labels
    ):

        members = idx[
            edge_labels == lab
        ]

        if len(members):
            comps.append(
                members
            )

    return comps


def max_component_extent(
    tvals,
    threshold,
    edge_i,
    edge_j
):

    """
    Largest supra-threshold connected component,
    measured by number of edges.

    Positive and negative networks are considered
    independently.
    """

    max_size = 0

    pos = components_from_mask(
        tvals >= threshold,
        edge_i,
        edge_j
    )

    neg = components_from_mask(
        tvals <= -threshold,
        edge_i,
        edge_j
    )

    for comp in pos + neg:

        max_size = max(
            max_size,
            len(comp)
        )

    return max_size


# ============================================================
# Mass-univariate GLM
# ============================================================

def observed_glm(
    Y,
    X,
    group_col
):

    """
    Fit all edges simultaneously.

    Y : n_subjects × n_edges
    X : full design matrix

    Returns:
        beta_group
        se_group
        t_group
        p_group
        residual_sd
        df
    """

    n, p = X.shape

    xtx_inv = np.linalg.inv(
        X.T @ X
    )

    pinv = (
        xtx_inv @ X.T
    )

    B = pinv @ Y

    fitted = X @ B
    resid = Y - fitted

    df = n - p

    sse = np.sum(
        resid ** 2,
        axis=0
    )

    mse = sse / df

    group_var = (
        mse
        * xtx_inv[
            group_col,
            group_col
        ]
    )

    group_var[
        group_var < 0
    ] = np.nan

    se = np.sqrt(
        group_var
    )

    beta = B[
        group_col
    ]

    with np.errstate(
        divide="ignore",
        invalid="ignore"
    ):

        tval = beta / se

    pval = (
        2
        * tdist.sf(
            np.abs(tval),
            df
        )
    )

    residual_sd = np.sqrt(
        mse
    )

    return (
        beta,
        se,
        tval,
        pval,
        residual_sd,
        df,
        xtx_inv
    )


# ============================================================
# Proper Freedman-Lane permutation
# ============================================================

def freedman_lane_nbs(
    Y,
    X,
    Z,
    group_col,
    edge_i,
    edge_j,
    thresholds,
    n_perm,
    seed
):

    """
    Freedman-Lane algorithm:

    1. Fit reduced nuisance model
           Y = Z gamma + error

    2. Save reduced fitted values + residuals.

    3. Permute residuals ACROSS SUBJECTS.

    4. Construct:
           Y* = Yhat_reduced + P(error)

    5. Fit full model:
           Y* = Z gamma + Group beta + error

    6. Store maximum NBS component extent.

    The same subject permutation is applied to every edge.
    """

    rng = np.random.default_rng(
        seed
    )

    n = Y.shape[0]

    # Reduced nuisance fit
    z_pinv = np.linalg.pinv(
        Z
    )

    gamma = z_pinv @ Y

    yhat0 = Z @ gamma

    e0 = Y - yhat0

    # Full design precomputation
    xtx_inv = np.linalg.inv(
        X.T @ X
    )

    df = n - X.shape[1]

    null_max = {
        thr:
            np.zeros(
                n_perm,
                dtype=np.int32
            )
        for thr in thresholds
    }

    progress_every = max(
        1,
        n_perm // 20
    )

    for b in range(n_perm):

        perm = rng.permutation(
            n
        )

        ystar = (
            yhat0
            + e0[perm, :]
        )

        # Full-model coefficients without explicitly
        # constructing fitted n×E matrices.
        xty = (
            X.T @ ystar
        )

        B = (
            xtx_inv @ xty
        )

        # SSE = y'y - beta'X'y
        y2 = np.sum(
            ystar ** 2,
            axis=0
        )

        explained = np.sum(
            B * xty,
            axis=0
        )

        sse = (
            y2
            - explained
        )

        # Numerical safety
        sse = np.maximum(
            sse,
            0
        )

        mse = (
            sse / df
        )

        se_g = np.sqrt(
            mse
            * xtx_inv[
                group_col,
                group_col
            ]
        )

        with np.errstate(
            divide="ignore",
            invalid="ignore"
        ):

            tperm = (
                B[group_col]
                / se_g
            )

        tperm[
            ~np.isfinite(tperm)
        ] = 0

        for thr in thresholds:

            null_max[thr][b] = (
                max_component_extent(
                    tperm,
                    thr,
                    edge_i,
                    edge_j
                )
            )

        if (
            (b + 1)
            % progress_every
            == 0
            or
            b == n_perm - 1
        ):

            print(
                f"    permutations "
                f"{b + 1}/{n_perm}"
            )

    return null_max


# ============================================================
# Load canonical edge data
# ============================================================

z = np.load(
    ARRAY_FILE,
    allow_pickle=True
)

sc = np.asarray(
    z["sc_log1p"],
    dtype=float
)

subjects = (
    z["subjects"]
    .astype(str)
)

visits = (
    z["visits"]
    .astype(str)
)

edge_i = np.asarray(
    z["edge_i"],
    dtype=int
)

edge_j = np.asarray(
    z["edge_j"],
    dtype=int
)

assert sc.shape == (
    68,
    3,
    6670
)

assert len(edge_i) == 6670
assert len(edge_j) == 6670

assert np.isnan(
    sc
).sum() == 0

assert set(visits) == set(
    VISITS
)

visit_idx = {
    v:
        int(
            np.where(
                visits == v
            )[0][0]
        )
    for v in VISITS
}

print(
    "PASS — structural edge array:",
    sc.shape
)


# ============================================================
# Subject metadata
# ============================================================

subject_order = pd.read_csv(
    SUBJECT_FILE
)

static = pd.read_csv(
    STATIC
)

subject_order[
    "subject_key"
] = subject_order[
    "subject_key"
].map(canon)

if "subject_key" not in static.columns:

    static = static.rename(
        columns={
            "subject":
                "subject_key"
        }
    )

static[
    "subject_key"
] = static[
    "subject_key"
].map(canon)

AGE_COL = find_col(
    static,
    [
        "baseline_age",
        "age_baseline",
        "baselineage",
        "age"
    ],
    "baseline age"
)

SEX_COL = find_col(
    static,
    [
        "sex",
        "Sex",
        "SEX",
        "sexe"
    ],
    "sex"
)

meta = static[
    [
        "subject_key",
        AGE_COL,
        SEX_COL
    ]
].copy()

meta = meta.rename(
    columns={
        AGE_COL:
            "baseline_age",

        SEX_COL:
            "sex"
    }
)

meta = meta.drop_duplicates(
    "subject_key"
)

# Prefer frozen group assignment already carried by
# 37a_subject_order.csv.
if "group" not in subject_order.columns:

    raise RuntimeError(
        "group missing from "
        "37a_subject_order.csv"
    )

meta = (
    subject_order[
        [
            "subject_key",
            "group"
        ]
    ]
    .merge(
        meta,
        on="subject_key",
        how="left",
        validate="one_to_one"
    )
)

meta = (
    meta.set_index(
        "subject_key"
    )
    .loc[
        [
            canon(s)
            for s in subjects
        ]
    ]
    .reset_index()
)

assert len(meta) == 68

meta[
    "baseline_age"
] = pd.to_numeric(
    meta[
        "baseline_age"
    ],
    errors="coerce"
)

if meta[
    "baseline_age"
].isna().any():

    raise RuntimeError(
        "Missing baseline age."
    )

meta[
    "group"
] = (
    meta[
        "group"
    ]
    .astype(str)
    .str.upper()
    .replace({
        "CONTROL":
            "HC",
        "C9ORF72":
            "C9"
    })
)

assert (
    meta[
        "group"
    ]
    .value_counts()
    .to_dict()
    == {
        "C9": 40,
        "HC": 28
    }
)

print(
    "PASS — edge cohort: "
    "C9=40, HC=28"
)


# ============================================================
# Design matrix
#
# Effect of interest:
#   group = 1 C9, 0 HC
#
# Nuisance:
#   intercept
#   standardized baseline age
#   sex dummy variable(s)
# ============================================================

group = (
    meta[
        "group"
    ]
    .eq("C9")
    .astype(float)
    .to_numpy()
)

age = meta[
    "baseline_age"
].to_numpy(
    dtype=float
)

age_z = (
    age
    - np.mean(age)
) / np.std(
    age,
    ddof=1
)

sex_dummy = pd.get_dummies(
    meta[
        "sex"
    ].astype(str),
    drop_first=True,
    dtype=float
)

Z_parts = [
    np.ones(
        len(meta)
    ),
    age_z,
]

z_names = [
    "Intercept",
    "baseline_age_z",
]

if sex_dummy.shape[1]:

    for c in sex_dummy.columns:

        Z_parts.append(
            sex_dummy[
                c
            ].to_numpy(
                dtype=float
            )
        )

        z_names.append(
            f"sex_{c}"
        )

Z = np.column_stack(
    Z_parts
)

X = np.column_stack([
    Z,
    group
])

group_col = (
    X.shape[1]
    - 1
)

assert (
    np.linalg.matrix_rank(X)
    == X.shape[1]
)

print(
    "PASS — design matrix:",
    X.shape,
    "columns =",
    z_names + ["C9"]
)


# ============================================================
# Edge lookup
# ============================================================

edges = pd.read_csv(
    EDGE_LOOKUP_FILE
)

assert len(edges) == 6670

assert np.array_equal(
    edges[
        "node_i"
    ].to_numpy(),
    edge_i
)

assert np.array_equal(
    edges[
        "node_j"
    ].to_numpy(),
    edge_j
)

print(
    "PASS — edge lookup: "
    "6670 unique upper-triangle edges"
)


# ============================================================
# Fit contrasts + NBS
# ============================================================

all_edge_results = []
all_components = []
null_rows = []

matrix_store = {}

for ci, (
    contrast,
    visit_pair
) in enumerate(
    CONTRASTS.items()
):

    later, baseline = (
        visit_pair
    )

    print(
        f"\nCONTRAST: {contrast}"
    )

    if baseline is None:

        # Baseline group difference
        Y = sc[
            :,
            visit_idx[later],
            :
        ].copy()

    else:

        # Subject-level longitudinal change.
        #
        # The C9 coefficient in this change outcome
        # is the longitudinal Group × Time contrast.
        Y = (
            sc[
                :,
                visit_idx[later],
                :
            ]
            -
            sc[
                :,
                visit_idx[baseline],
                :
            ]
        )

    assert Y.shape == (
        68,
        6670
    )

    assert np.isfinite(
        Y
    ).all()

    # --------------------------------------------------------
    # Observed mass-univariate edge GLM
    # --------------------------------------------------------

    (
        beta,
        se,
        tval,
        pval,
        residual_sd,
        df,
        xtx_inv
    ) = observed_glm(
        Y,
        X,
        group_col
    )

    # Residual-standardized adjusted effect.
    with np.errstate(
        divide="ignore",
        invalid="ignore"
    ):

        standardized_beta = (
            beta
            / residual_sd
        )

    # --------------------------------------------------------
    # Edgewise BH-FDR across 6670 unique edges
    # --------------------------------------------------------

    valid_p = np.isfinite(
        pval
    )

    qval = np.full(
        len(pval),
        np.nan
    )

    fdr_sig = np.zeros(
        len(pval),
        dtype=bool
    )

    if valid_p.sum():

        reject, q, _, _ = (
            multipletests(
                pval[valid_p],
                alpha=0.05,
                method="fdr_bh"
            )
        )

        qval[
            valid_p
        ] = q

        fdr_sig[
            valid_p
        ] = reject

    print(
        "  edgewise FDR q<0.05:",
        int(
            fdr_sig.sum()
        ),
        "/ 6670"
    )

    # --------------------------------------------------------
    # Freedman-Lane NBS
    # --------------------------------------------------------

    print(
        f"  NBS: {N_PERM} permutations"
    )

    null_max = (
        freedman_lane_nbs(
            Y=Y,
            X=X,
            Z=Z,
            group_col=group_col,
            edge_i=edge_i,
            edge_j=edge_j,
            thresholds=NBS_THRESHOLDS,
            n_perm=N_PERM,
            seed=SEED + ci
        )
    )

    # Per-edge NBS annotations for PRIMARY threshold.
    primary_component = np.zeros(
        6670,
        dtype=int
    )

    primary_p = np.full(
        6670,
        np.nan
    )

    primary_sig = np.zeros(
        6670,
        dtype=bool
    )

    component_counter = 0

    for thr in NBS_THRESHOLDS:

        null = null_max[
            thr
        ]

        # Null audit
        null_rows.append({
            "contrast":
                contrast,

            "threshold":
                thr,

            "n_permutations":
                N_PERM,

            "null_mean_max_extent":
                float(
                    np.mean(null)
                ),

            "null_median_max_extent":
                float(
                    np.median(null)
                ),

            "null_95pct_max_extent":
                float(
                    np.quantile(
                        null,
                        0.95
                    )
                ),

            "null_99pct_max_extent":
                float(
                    np.quantile(
                        null,
                        0.99
                    )
                ),

            "null_max_extent":
                int(
                    np.max(null)
                ),
        })

        for sign_name, mask in [

            (
                "positive",
                tval >= thr
            ),

            (
                "negative",
                tval <= -thr
            )

        ]:

            comps = (
                components_from_mask(
                    mask,
                    edge_i,
                    edge_j
                )
            )

            for comp in comps:

                component_counter += 1

                extent = len(
                    comp
                )

                # +1 correction
                p_fwe = (
                    1
                    + np.sum(
                        null
                        >= extent
                    )
                ) / (
                    N_PERM
                    + 1
                )

                nodes = np.unique(
                    np.concatenate([
                        edge_i[comp],
                        edge_j[comp]
                    ])
                )

                all_components.append({
                    "contrast":
                        contrast,

                    "figure_stage":
                        FIGURE_STAGE[
                            contrast
                        ],

                    "threshold":
                        thr,

                    "component_id":
                        component_counter,

                    "sign":
                        sign_name,

                    "n_edges":
                        extent,

                    "n_nodes":
                        len(nodes),

                    "p_fwe":
                        p_fwe,

                    "fwe_significant":
                        p_fwe < 0.05,

                    "mean_t":
                        float(
                            np.mean(
                                tval[comp]
                            )
                        ),

                    "max_abs_t":
                        float(
                            np.max(
                                np.abs(
                                    tval[comp]
                                )
                            )
                        ),

                    "roi_nodes":
                        ";".join(
                            map(
                                str,
                                nodes + 1
                            )
                        ),
                })

                if np.isclose(
                    thr,
                    PRIMARY_THRESHOLD
                ):

                    primary_component[
                        comp
                    ] = component_counter

                    primary_p[
                        comp
                    ] = p_fwe

                    if p_fwe < 0.05:

                        primary_sig[
                            comp
                        ] = True

    print(
        "  primary NBS significant edges:",
        int(
            primary_sig.sum()
        )
    )

    # --------------------------------------------------------
    # Edge output
    # --------------------------------------------------------

    r = edges.copy()

    r.insert(
        0,
        "contrast",
        contrast
    )

    r.insert(
        1,
        "figure_stage",
        FIGURE_STAGE[
            contrast
        ]
    )

    r[
        "estimate"
    ] = beta

    r[
        "se"
    ] = se

    r[
        "t"
    ] = tval

    r[
        "p"
    ] = pval

    r[
        "q"
    ] = qval

    r[
        "fdr_significant"
    ] = fdr_sig

    r[
        "residual_sd"
    ] = residual_sd

    r[
        "standardized_effect"
    ] = standardized_beta

    r[
        "n_subjects"
    ] = len(meta)

    r[
        "df"
    ] = df

    r[
        "nbs_primary_threshold"
    ] = PRIMARY_THRESHOLD

    r[
        "nbs_component"
    ] = primary_component

    r[
        "nbs_p_fwe"
    ] = primary_p

    r[
        "nbs_significant"
    ] = primary_sig

    # Interpretation label:
    #
    # Negative DiD = greater structural decline in C9
    # relative to HC.
    #
    # Positive DiD = relative preservation / less decline
    # in C9 relative to HC.
    #
    # At baseline simply means lower/higher C9 SC.
    if contrast == "C9-HC_M000":

        interpretation = np.where(
            beta < 0,
            "lower_SC_in_C9",
            np.where(
                beta > 0,
                "higher_SC_in_C9",
                "no_direction"
            )
        )

    else:

        interpretation = np.where(
            beta < 0,
            "relative_breakage_C9",
            np.where(
                beta > 0,
                "relative_preservation_C9",
                "no_direction"
            )
        )

    r[
        "effect_direction"
    ] = interpretation

    all_edge_results.append(
        r
    )

    # --------------------------------------------------------
    # Matrix vectors for plotting
    # --------------------------------------------------------

    beta_mat = np.zeros(
        (NROI, NROI),
        dtype=np.float32
    )

    t_mat = np.zeros(
        (NROI, NROI),
        dtype=np.float32
    )

    nbs_mat = np.zeros(
        (NROI, NROI),
        dtype=np.int8
    )

    fdr_mat = np.zeros(
        (NROI, NROI),
        dtype=np.int8
    )

    beta_mat[
        edge_i,
        edge_j
    ] = beta

    beta_mat[
        edge_j,
        edge_i
    ] = beta

    t_mat[
        edge_i,
        edge_j
    ] = tval

    t_mat[
        edge_j,
        edge_i
    ] = tval

    nbs_mat[
        edge_i,
        edge_j
    ] = primary_sig.astype(
        np.int8
    )

    nbs_mat[
        edge_j,
        edge_i
    ] = primary_sig.astype(
        np.int8
    )

    fdr_mat[
        edge_i,
        edge_j
    ] = fdr_sig.astype(
        np.int8
    )

    fdr_mat[
        edge_j,
        edge_i
    ] = fdr_sig.astype(
        np.int8
    )

    matrix_store[
        f"{FIGURE_STAGE[contrast]}__effect"
    ] = beta_mat

    matrix_store[
        f"{FIGURE_STAGE[contrast]}__t"
    ] = t_mat

    matrix_store[
        f"{FIGURE_STAGE[contrast]}__nbs"
    ] = nbs_mat

    matrix_store[
        f"{FIGURE_STAGE[contrast]}__fdr"
    ] = fdr_mat


# ============================================================
# Save edge-level results
# ============================================================

edge_results = pd.concat(
    all_edge_results,
    ignore_index=True
)

assert len(
    edge_results
) == (
    3
    * 6670
)

OUT_EDGES = (
    MODEL_DIR
    / "42_structural_edge_group_time.csv"
)

edge_results.to_csv(
    OUT_EDGES,
    index=False
)


# ============================================================
# Save NBS components
# ============================================================

components = pd.DataFrame(
    all_components
)

OUT_COMPONENTS = (
    NBS_DIR
    / "43_structural_nbs_components.csv"
)

components.to_csv(
    OUT_COMPONENTS,
    index=False
)


# ============================================================
# Primary-threshold NBS edge table
# ============================================================

nbs_edges = edge_results[
    edge_results[
        "nbs_component"
    ] > 0
].copy()

OUT_NBS_EDGES = (
    NBS_DIR
    / "44_structural_nbs_edges_primary.csv"
)

nbs_edges.to_csv(
    OUT_NBS_EDGES,
    index=False
)


# ============================================================
# Null-distribution summary
# ============================================================

null_summary = pd.DataFrame(
    null_rows
)

OUT_NULL = (
    NBS_DIR
    / "45_structural_nbs_null_summary.csv"
)

null_summary.to_csv(
    OUT_NULL,
    index=False
)


# ============================================================
# Save synchronized plotting matrices
# ============================================================

OUT_VECTORS = (
    VECTOR_DIR
    / "46_structural_edge_spatial_vectors.npz"
)

np.savez_compressed(
    OUT_VECTORS,
    **matrix_store
)


# ============================================================
# Model / design QC
# ============================================================

qc = pd.DataFrame([
    {
        "metric":
            "subjects",

        "value":
            len(meta)
    },

    {
        "metric":
            "C9",

        "value":
            int(
                (group == 1).sum()
            )
    },

    {
        "metric":
            "HC",

        "value":
            int(
                (group == 0).sum()
            )
    },

    {
        "metric":
            "regions",

        "value":
            NROI
    },

    {
        "metric":
            "unique_edges",

        "value":
            6670
    },

    {
        "metric":
            "contrasts",

        "value":
            len(CONTRASTS)
    },

    {
        "metric":
            "NBS_permutations",

        "value":
            N_PERM
    },

    {
        "metric":
            "primary_NBS_threshold",

        "value":
            PRIMARY_THRESHOLD
    },

    {
        "metric":
            "SC_missing_values",

        "value":
            int(
                np.isnan(sc).sum()
            )
    },
])

OUT_QC = (
    QC_DIR
    / "11_structural_edge_nbs_QC.csv"
)

qc.to_csv(
    OUT_QC,
    index=False
)


# ============================================================
# Compact manuscript summary
# ============================================================

summary_rows = []

for contrast, d in edge_results.groupby(
    "contrast"
):

    summary_rows.append({
        "contrast":
            contrast,

        "figure_stage":
            FIGURE_STAGE[
                contrast
            ],

        "edges_tested":
            len(d),

        "negative_edges":
            int(
                (d["estimate"] < 0)
                .sum()
            ),

        "positive_edges":
            int(
                (d["estimate"] > 0)
                .sum()
            ),

        "edgewise_FDR_q05":
            int(
                d[
                    "fdr_significant"
                ].sum()
            ),

        "NBS_significant_edges":
            int(
                d[
                    "nbs_significant"
                ].sum()
            ),

        "max_abs_t":
            float(
                d[
                    "t"
                ]
                .abs()
                .max()
            ),
    })

summary = pd.DataFrame(
    summary_rows
)

OUT_SUMMARY = (
    QC_DIR
    / "12_structural_edge_nbs_summary.csv"
)

summary.to_csv(
    OUT_SUMMARY,
    index=False
)


# ============================================================
# Final audit
# ============================================================

print(
    "\nPASS — structural edge modelling + NBS complete"
)

print(
    "\nPRIMARY RESULTS"
)

print(
    summary.to_string(
        index=False
    )
)

if len(components):

    print(
        "\nNBS COMPONENTS q/FWE < 0.05"
    )

    sigcomp = components[
        components[
            "fwe_significant"
        ]
    ]

    if len(sigcomp):

        print(
            sigcomp[
                [
                    "contrast",
                    "threshold",
                    "sign",
                    "n_edges",
                    "n_nodes",
                    "p_fwe"
                ]
            ]
            .to_string(
                index=False
            )
        )

    else:

        print(
            "None"
        )

else:

    print(
        "\nNBS COMPONENTS: none"
    )

print(
    "\nSaved:"
)

for p in [
    OUT_EDGES,
    OUT_COMPONENTS,
    OUT_NBS_EDGES,
    OUT_NULL,
    OUT_VECTORS,
    OUT_QC,
    OUT_SUMMARY,
]:

    print(
        " ",
        p
    )
