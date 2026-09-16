#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(mgcv))

base <- Sys.getenv(
  "BASE",
  unset="/network/iss/levy/migliaccio/multiscale/data/paris_01"
)

root <- file.path(base, "derivatives/connectomes")
out  <- file.path(root, "13_regional_percolation_cascade")

dir.create(
  file.path(out, "models"),
  showWarnings=FALSE,
  recursive=TRUE
)

inp <- file.path(
  out,
  "integrated_subject_node_table.csv.gz"
)

d <- read.csv(
  gzfile(inp),
  stringsAsFactors=FALSE
)

# ------------------------------------------------------------
# MODEL-SPECIFIC COMPLETE CASES
# ------------------------------------------------------------
prep_model_data <- function(data, vars) {

  x <- data

  ok <- rep(TRUE, nrow(x))

  for (v in vars) {

    if (is.numeric(x[[v]])) {
      ok <- ok & is.finite(x[[v]])
    } else {
      ok <- ok & !is.na(x[[v]])
    }
  }

  x <- x[ok, , drop=FALSE]

  # Critical fix:
  # drop factor levels AFTER complete-case selection.
  x$subject <- droplevels(factor(x$subject))
  x$node    <- droplevels(factor(x$node))

  x
}

common_vars <- c(
  "damage12_signed",
  "exposure01_loo_signed",
  "prior_self_damage01_signed",
  "log1p_baseline_strength_raw",
  "subject",
  "node"
)

primary_data <- prep_model_data(
  d,
  c(
    common_vars,
    "impact_composite_z_M016"
  )
)

eff_data <- prep_model_data(
  d,
  c(
    common_vars,
    "impact_efficiency_z_M016"
  )
)

lambda_data <- prep_model_data(
  d,
  c(
    common_vars,
    "impact_lambda2_z_M016"
  )
)

cat("============================================================\n")
cat("MODEL DATA\n")
cat("============================================================\n")

cat(
  "PRIMARY:",
  nrow(primary_data), "rows |",
  nlevels(primary_data$subject), "subjects |",
  nlevels(primary_data$node), "nodes\n"
)

cat(
  "EFFICIENCY:",
  nrow(eff_data), "rows |",
  nlevels(eff_data$subject), "subjects |",
  nlevels(eff_data$node), "nodes\n"
)

cat(
  "LAMBDA2:",
  nrow(lambda_data), "rows |",
  nlevels(lambda_data$subject), "subjects |",
  nlevels(lambda_data$node), "nodes\n"
)

threads <- as.integer(
  Sys.getenv(
    "SLURM_CPUS_PER_TASK",
    unset="8"
  )
)


# ------------------------------------------------------------
# PRIMARY MODEL
# ------------------------------------------------------------
cat("\n===== PRIMARY MODEL =====\n")

m_primary <- bam(
  damage12_signed ~
    s(exposure01_loo_signed, k=5) +
    s(prior_self_damage01_signed, k=5) +
    s(impact_composite_z_M016, k=5) +
    ti(
      exposure01_loo_signed,
      impact_composite_z_M016,
      k=c(5,5)
    ) +
    s(log1p_baseline_strength_raw, k=5) +
    s(subject, bs="re") +
    s(node, bs="re"),
  data=primary_data,
  method="fREML",
  discrete=TRUE,
  nthreads=threads
)

cat("PRIMARY: PASS\n")


# ------------------------------------------------------------
# EFFICIENCY-Z SENSITIVITY
# ------------------------------------------------------------
cat("\n===== EFFICIENCY-Z SENSITIVITY =====\n")

m_eff <- bam(
  damage12_signed ~
    s(exposure01_loo_signed, k=5) +
    s(prior_self_damage01_signed, k=5) +
    s(impact_efficiency_z_M016, k=5) +
    ti(
      exposure01_loo_signed,
      impact_efficiency_z_M016,
      k=c(5,5)
    ) +
    s(log1p_baseline_strength_raw, k=5) +
    s(subject, bs="re") +
    s(node, bs="re"),
  data=eff_data,
  method="fREML",
  discrete=TRUE,
  nthreads=threads
)

cat("EFFICIENCY: PASS\n")


# ------------------------------------------------------------
# LAMBDA2-Z SENSITIVITY
# ------------------------------------------------------------
cat("\n===== LAMBDA2-Z SENSITIVITY =====\n")

m_l2 <- bam(
  damage12_signed ~
    s(exposure01_loo_signed, k=5) +
    s(prior_self_damage01_signed, k=5) +
    s(impact_lambda2_z_M016, k=5) +
    ti(
      exposure01_loo_signed,
      impact_lambda2_z_M016,
      k=c(5,5)
    ) +
    s(log1p_baseline_strength_raw, k=5) +
    s(subject, bs="re") +
    s(node, bs="re"),
  data=lambda_data,
  method="fREML",
  discrete=TRUE,
  nthreads=threads
)

cat("LAMBDA2: PASS\n")


# ------------------------------------------------------------
# SAVE MODEL SUMMARIES
# ------------------------------------------------------------
capture.output(
  summary(m_primary),
  file=file.path(
    out,
    "models",
    "integrated_primary_model_summary.txt"
  )
)

capture.output(
  summary(m_eff),
  file=file.path(
    out,
    "models",
    "integrated_efficiency_model_summary.txt"
  )
)

capture.output(
  summary(m_l2),
  file=file.path(
    out,
    "models",
    "integrated_lambda2_model_summary.txt"
  )
)

saveRDS(
  m_primary,
  file.path(
    out,
    "models",
    "integrated_primary_model.rds"
  )
)

saveRDS(
  m_eff,
  file.path(
    out,
    "models",
    "integrated_efficiency_model.rds"
  )
)

saveRDS(
  m_l2,
  file.path(
    out,
    "models",
    "integrated_lambda2_model.rds"
  )
)


# ------------------------------------------------------------
# PRIMARY PREDICTIONS / RESILIENCE
# ------------------------------------------------------------
primary_data$predicted_integrated_damage12 <- predict(
  m_primary,
  newdata=primary_data,
  type="response"
)

# Positive =
# less observed damage than predicted by the network model.
primary_data$integrated_network_resilience <-
  primary_data$predicted_integrated_damage12 -
  primary_data$damage12_signed


keep <- c(
  "subject",
  "node",
  "roi",
  "damage12_signed",
  "predicted_integrated_damage12",
  "integrated_network_resilience",
  "exposure01_loo_signed",
  "prior_self_damage01_signed",
  "impact_composite_z_M016",
  "impact_efficiency_z_M016",
  "impact_lambda2_z_M016",
  "impact_efficiency_relative_M016",
  "impact_lambda2_relative_M016",
  "log1p_baseline_strength_raw"
)

write.csv(
  primary_data[, keep],
  file.path(
    out,
    "models",
    "integrated_network_resilience.csv"
  ),
  row.names=FALSE
)


# ------------------------------------------------------------
# MODEL COMPARISON
# ------------------------------------------------------------
cmp <- data.frame(
  model=c(
    "primary_composite",
    "efficiency_z",
    "lambda2_z"
  ),
  n=c(
    nobs(m_primary),
    nobs(m_eff),
    nobs(m_l2)
  ),
  subjects=c(
    nlevels(primary_data$subject),
    nlevels(eff_data$subject),
    nlevels(lambda_data$subject)
  ),
  deviance_explained=c(
    summary(m_primary)$dev.expl,
    summary(m_eff)$dev.expl,
    summary(m_l2)$dev.expl
  ),
  adjusted_r2=c(
    summary(m_primary)$r.sq,
    summary(m_eff)$r.sq,
    summary(m_l2)$r.sq
  ),
  fREML=c(
    m_primary$gcv.ubre,
    m_eff$gcv.ubre,
    m_l2$gcv.ubre
  )
)

write.csv(
  cmp,
  file.path(
    out,
    "models",
    "model_comparison.csv"
  ),
  row.names=FALSE
)

cat("\n============================================================\n")
cat("PASS — integrated GAMM stage complete.\n")
cat("============================================================\n")
