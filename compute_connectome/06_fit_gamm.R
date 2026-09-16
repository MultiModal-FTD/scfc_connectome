#!/usr/bin/env Rscript
suppressPackageStartupMessages({ library(mgcv) })
args <- commandArgs(trailingOnly=TRUE)
if (length(args) < 2) stop("Usage: 06_fit_gamm.R <fixed_axis_scores_long.csv> <outdir> [disease_time_column]")
infile <- args[[1]]; outdir <- args[[2]]; disease_col <- ifelse(length(args)>=3,args[[3]],"disease_time")
dir.create(outdir, recursive=TRUE, showWarnings=FALSE)
d <- read.csv(infile, check.names=FALSE)
d$subject <- factor(d$subject)
time_col <- if (disease_col %in% names(d) && any(is.finite(d[[disease_col]]))) disease_col else "month"
sc_cols <- grep("^sc_lv[0-9]+$", names(d), value=TRUE)
results <- list(); residual_rows <- d[,c("subject","visit"),drop=FALSE]
for (sc in sc_cols) {
  lv <- sub("sc_","",sc); fc <- paste0("fc_",lv)
  dd <- d[is.finite(d[[sc]]) & is.finite(d[[fc]]) & is.finite(d[[time_col]]),]
  if (nrow(dd) < 10) next
  # k is intentionally modest because there are only 3 scheduled visits; continuous disease time is preferred when available.
  form <- as.formula(sprintf("%s ~ s(%s, k=5) + s(%s, k=3) + ti(%s,%s,k=c(5,3)) + s(subject, bs='re')", fc, sc, time_col, sc, time_col))
  fit <- bam(form, data=dd, method="fREML", discrete=TRUE)
  saveRDS(fit, file.path(outdir,paste0(lv,"_gamm.rds")))
  capture.output(summary(fit), file=file.path(outdir,paste0(lv,"_summary.txt")))
  dd$predicted_fc <- predict(fit,newdata=dd,type="response")
  dd$residual_sf <- dd[[fc]] - dd$predicted_fc
  rr <- dd[,c("subject","visit",sc,fc,"predicted_fc","residual_sf")]
  names(rr)[3:4] <- c("sc_score","fc_score")
  rr$lv <- lv
  results[[lv]] <- rr
}
if (length(results)) write.csv(do.call(rbind,results), file.path(outdir,"structure_function_residuals.csv"), row.names=FALSE)
