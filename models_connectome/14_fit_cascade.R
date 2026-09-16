#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(mgcv))
args <- commandArgs(trailingOnly=TRUE)
if (length(args) < 2) stop('Usage: 14_fit_cascade.R <cascade_exposure_long.csv> <output_dir>')
input <- args[[1]]; outdir <- args[[2]]; dir.create(outdir,recursive=TRUE,showWarnings=FALSE)
d <- read.csv(input,stringsAsFactors=FALSE)
req <- c('subject','node','damage12_signed','exposure01_loo_signed','log1p_baseline_strength_raw','prior_self_damage01_signed')
miss <- setdiff(req,names(d)); if(length(miss)) stop(paste('Missing columns:',paste(miss,collapse=', ')))
d$subject <- factor(d$subject); d$node <- factor(d$node); d <- d[complete.cases(d[,req]),]
form <- damage12_signed ~ s(exposure01_loo_signed,k=5) + s(prior_self_damage01_signed,k=5) + s(log1p_baseline_strength_raw,k=5) + s(subject,bs='re') + s(node,bs='re')
m <- bam(form,data=d,method='fREML',discrete=TRUE)
saveRDS(m,file.path(outdir,'cascade_primary_model.rds')); capture.output(summary(m),file=file.path(outdir,'cascade_primary_model_summary.txt'))
d$predicted_damage12 <- as.numeric(predict(m,newdata=d)); d$structural_resilience <- d$predicted_damage12 - d$damage12_signed
write.csv(d[,c('subject','node','damage12_signed','predicted_damage12','structural_resilience','exposure01_loo_signed','prior_self_damage01_signed','log1p_baseline_strength_raw')],file.path(outdir,'structural_resilience.csv'),row.names=FALSE)
cat('Cascade rows:',nrow(d),'\n'); cat('Subjects:',length(unique(d$subject)),'\n'); cat('Nodes:',length(unique(d$node)),'\n'); cat('Positive structural_resilience = less damage than expected.\n')
