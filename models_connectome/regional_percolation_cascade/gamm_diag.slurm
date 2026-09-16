#!/usr/bin/env bash
#SBATCH --job-name=GAMM_DIAG
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/GAMM_DIAG_%j.out
#SBATCH --error=/network/iss/levy/migliaccio/multiscale/data/paris_01/derivatives/connectomes/logs/GAMM_DIAG_%j.err

set -euo pipefail

BASE=/network/iss/levy/migliaccio/multiscale/data/paris_01
OUT="$BASE/derivatives/connectomes/13_regional_percolation_cascade"

module purge
module load R/4.4.3

Rscript - "$OUT" <<'RS'
suppressPackageStartupMessages(library(mgcv))

out <- commandArgs(trailingOnly=TRUE)[1]

d <- read.csv(
  gzfile(file.path(out, "integrated_subject_node_table.csv.gz")),
  stringsAsFactors=FALSE
)

d$subject <- factor(d$subject)
d$node <- factor(d$node)

prep <- function(vars) {
  x <- d
  ok <- rep(TRUE, nrow(x))

  for (v in vars) {
    if (is.numeric(x[[v]])) {
      ok <- ok & is.finite(x[[v]])
    } else {
      ok <- ok & !is.na(x[[v]])
    }
  }

  x <- x[ok, , drop=FALSE]
  x$subject <- droplevels(factor(x$subject))
  x$node <- droplevels(factor(x$node))
  x
}

test_model <- function(name, formula, vars) {
  x <- prep(vars)

  cat("\n============================================================\n")
  cat(name, "\n")
  cat(
    "rows:", nrow(x),
    "subjects:", nlevels(x$subject),
    "nodes:", nlevels(x$node), "\n"
  )

  ans <- tryCatch({
    gam(formula, data=x, method="REML", fit=FALSE)
    "PASS"
  }, error=function(e) {
    paste("FAIL:", conditionMessage(e))
  })

  cat(ans, "\n")
}

basevars <- c(
  "damage12_signed",
  "exposure01_loo_signed",
  "prior_self_damage01_signed",
  "impact_composite_z_M016",
  "log1p_baseline_strength_raw",
  "subject","node"
)

test_model(
  "01 EXPOSURE",
  damage12_signed ~ s(exposure01_loo_signed, k=5),
  basevars
)

test_model(
  "02 PRIOR DAMAGE",
  damage12_signed ~
    s(exposure01_loo_signed, k=5) +
    s(prior_self_damage01_signed, k=5),
  basevars
)

test_model(
  "03 PERCOLATION",
  damage12_signed ~
    s(exposure01_loo_signed, k=5) +
    s(prior_self_damage01_signed, k=5) +
    s(impact_composite_z_M016, k=5),
  basevars
)

test_model(
  "04 INTERACTION",
  damage12_signed ~
    s(exposure01_loo_signed, k=5) +
    s(prior_self_damage01_signed, k=5) +
    s(impact_composite_z_M016, k=5) +
    ti(exposure01_loo_signed, impact_composite_z_M016, k=c(5,5)),
  basevars
)

test_model(
  "05 TOPOLOGY",
  damage12_signed ~
    s(exposure01_loo_signed, k=5) +
    s(prior_self_damage01_signed, k=5) +
    s(impact_composite_z_M016, k=5) +
    ti(exposure01_loo_signed, impact_composite_z_M016, k=c(5,5)) +
    s(log1p_baseline_strength_raw, k=5),
  basevars
)

test_model(
  "06 SUBJECT RE",
  damage12_signed ~
    s(exposure01_loo_signed, k=5) +
    s(prior_self_damage01_signed, k=5) +
    s(impact_composite_z_M016, k=5) +
    ti(exposure01_loo_signed, impact_composite_z_M016, k=c(5,5)) +
    s(log1p_baseline_strength_raw, k=5) +
    s(subject, bs="re"),
  basevars
)

test_model(
  "07 FULL PRIMARY",
  damage12_signed ~
    s(exposure01_loo_signed, k=5) +
    s(prior_self_damage01_signed, k=5) +
    s(impact_composite_z_M016, k=5) +
    ti(exposure01_loo_signed, impact_composite_z_M016, k=c(5,5)) +
    s(log1p_baseline_strength_raw, k=5) +
    s(subject, bs="re") +
    s(node, bs="re"),
  basevars
)

test_model(
  "08 EFFICIENCY",
  damage12_signed ~
    s(exposure01_loo_signed, k=5) +
    s(prior_self_damage01_signed, k=5) +
    s(impact_efficiency_relative_M016, k=5) +
    ti(exposure01_loo_signed, impact_efficiency_relative_M016, k=c(5,5)) +
    s(log1p_baseline_strength_raw, k=5) +
    s(subject, bs="re") +
    s(node, bs="re"),
  c(
    "damage12_signed","exposure01_loo_signed",
    "prior_self_damage01_signed",
    "impact_efficiency_relative_M016",
    "log1p_baseline_strength_raw","subject","node"
  )
)

test_model(
  "09 LAMBDA2",
  damage12_signed ~
    s(exposure01_loo_signed, k=5) +
    s(prior_self_damage01_signed, k=5) +
    s(impact_lambda2_relative_M016, k=5) +
    ti(exposure01_loo_signed, impact_lambda2_relative_M016, k=c(5,5)) +
    s(log1p_baseline_strength_raw, k=5) +
    s(subject, bs="re") +
    s(node, bs="re"),
  c(
    "damage12_signed","exposure01_loo_signed",
    "prior_self_damage01_signed",
    "impact_lambda2_relative_M016",
    "log1p_baseline_strength_raw","subject","node"
  )
)

cat("\nMODEL-CONSTRUCTION AUDIT COMPLETE\n")
RS
