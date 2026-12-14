#!/usr/bin/env Rscript
#' Insurance customer propensity modeling — reconstructed implementation
#'
#' Downloads the public TICDATA2000 benchmark data from UCI, fits a
#' logistic regression baseline and a cross-validated LASSO, and evaluates
#' both on the held-out 4,000-customer evaluation set: ROC AUC with DeLong
#' confidence intervals, paired DeLong comparison, decile lift, and the
#' top-800 targeting strategy under a fixed contact budget.
#'
#' Usage (from the repository root): Rscript scripts/run_analysis.R

suppressPackageStartupMessages({
  library(glmnet)
  library(pROC)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
root <- if (length(file_arg) > 0) {
  normalizePath(file.path(dirname(sub("^--file=", "", file_arg[1])), ".."))
} else {
  getwd()
}
for (f in c("data.R", "modeling.R", "evaluation.R")) {
  source(file.path(root, "R", f))
}
dir.create(file.path(root, "results", "figures"),
           recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(root, "data", "sample"),
           recursive = TRUE, showWarnings = FALSE)

set.seed(20261214)

## ---- Data (real public benchmark) -----------------------------------------
dat <- load_tic_data(file.path(root, "data", "raw"))
cat(sprintf("Train: %d rows, %d positives (%.2f%%)\n",
            length(dat$y_train), sum(dat$y_train),
            100 * mean(dat$y_train)))
cat(sprintf("Eval:  %d rows, %d positives (%.2f%%)\n",
            length(dat$y_eval), sum(dat$y_eval),
            100 * mean(dat$y_eval)))
write.csv(head(data.frame(dat$x_train, caravan = dat$y_train), 200),
          file.path(root, "data", "sample", "ticdata2000_sample.csv"),
          row.names = FALSE)

## ---- Models ----------------------------------------------------------------
std <- standardise(dat$x_train, dat$x_eval)
logistic <- fit_logistic(std$train, dat$y_train)
pred_logistic <- predict_logistic(logistic, std$eval)

lasso <- fit_lasso(dat$x_train, dat$y_train)
pred_lasso <- predict_lasso(lasso, dat$x_eval, s = "lambda.min")
pred_lasso_1se <- predict_lasso(lasso, dat$x_eval, s = "lambda.1se")
lasso_coef <- lasso_coefficients(lasso, s = "lambda.min")
lasso_coef_1se <- lasso_coefficients(lasso, s = "lambda.1se")
cat(sprintf("LASSO lambda.min = %.5f (%d variables); lambda.1se = %.5f (%d variables)\n",
            lasso$lambda.min, nrow(lasso_coef),
            lasso$lambda.1se, nrow(lasso_coef_1se)))

## ---- Evaluation -------------------------------------------------------------
auc_logistic <- auc_with_ci(dat$y_eval, pred_logistic)
auc_lasso <- auc_with_ci(dat$y_eval, pred_lasso)
auc_lasso_1se <- auc_with_ci(dat$y_eval, pred_lasso_1se)
delong <- paired_delong(dat$y_eval, pred_lasso, pred_logistic)
cat(sprintf("Eval AUC logistic %.4f (%.4f-%.4f)\n",
            auc_logistic$auc, auc_logistic$ci_lower, auc_logistic$ci_upper))
cat(sprintf("Eval AUC LASSO    %.4f (%.4f-%.4f)\n",
            auc_lasso$auc, auc_lasso$ci_lower, auc_lasso$ci_upper))
cat(sprintf("Paired DeLong (LASSO vs logistic) p = %.4f\n", delong$p_value))

top800_lasso <- top_k_performance(dat$y_eval, pred_lasso, k = 800)
top800_logistic <- top_k_performance(dat$y_eval, pred_logistic, k = 800)
cat(sprintf("Top-800 captures: LASSO %d, logistic %d, random benchmark %.1f\n",
            top800_lasso$positives_captured,
            top800_logistic$positives_captured,
            top800_lasso$random_benchmark_captured))

lift_table <- decile_lift(dat$y_eval, pred_lasso)
economics <- targeting_economics(top800_lasso)
cal_lasso <- calibration_summary(dat$y_eval, pred_lasso)
cal_logistic <- calibration_summary(dat$y_eval, pred_logistic)
logistic_coef <- logistic_coefficients(logistic)

## ---- Figures (base graphics, PNG + SVG) -------------------------------------
save_plot <- function(name, plot_fn, width = 900, height = 650) {
  png(file.path(root, "results", "figures", paste0(name, ".png")),
      width = width, height = height, res = 130)
  plot_fn(); dev.off()
  svg(file.path(root, "results", "figures", paste0(name, ".svg")),
      width = width / 130, height = height / 130)
  plot_fn(); dev.off()
}

save_plot("roc_curves", function() {
  plot(auc_lasso$roc, col = "steelblue", lwd = 2,
       main = "ROC curves on the evaluation set (4,000 customers)")
  lines(auc_logistic$roc, col = "firebrick", lwd = 2)
  legend("bottomright",
         c(sprintf("LASSO (AUC %.3f)", auc_lasso$auc),
           sprintf("Logistic (AUC %.3f)", auc_logistic$auc)),
         col = c("steelblue", "firebrick"), lwd = 2, bty = "n")
})

save_plot("lift_and_gains", function() {
  par(mfrow = c(1, 2), mar = c(4.2, 4.2, 2.5, 1))
  barplot(lift_table$lift, names.arg = lift_table$decile,
          col = "steelblue", border = "white",
          xlab = "Score decile (1 = highest)", ylab = "Lift vs base rate",
          main = "Decile lift (LASSO)")
  abline(h = 1, col = "firebrick", lty = 2)
  plot(c(0, lift_table$decile * 10), c(0, lift_table$cumulative_recall * 100),
       type = "b", pch = 19, col = "steelblue",
       xlab = "% of customers contacted",
       ylab = "% of buyers captured",
       main = "Cumulative gains (LASSO)")
  abline(0, 1, col = "firebrick", lty = 2)
})

save_plot("lasso_coefficients", function() {
  top <- head(lasso_coef, 20)
  top <- top[order(top$coefficient), ]
  barplot(top$coefficient, names.arg = top$feature, horiz = TRUE,
          las = 1, cex.names = 0.75,
          col = ifelse(top$coefficient > 0, "steelblue", "firebrick"),
          border = "white", xlab = "LASSO coefficient (standardised scale)",
          main = "Largest LASSO coefficients at lambda.min")
})

save_plot("lasso_cv", function() {
  plot(lasso, main = "LASSO cross-validation (AUC vs log lambda)")
})

## ---- Machine-readable summary ------------------------------------------------
summary_list <- list(
  data_provenance = paste(
    "Real public TICDATA2000 benchmark data downloaded from the UCI",
    "Machine Learning Repository (Insurance Company Benchmark COIL 2000)."),
  train_n = length(dat$y_train),
  train_positives = sum(dat$y_train),
  eval_n = length(dat$y_eval),
  eval_positives = sum(dat$y_eval),
  lasso = list(
    lambda_min = lasso$lambda.min,
    n_variables_lambda_min = nrow(lasso_coef),
    lambda_1se = lasso$lambda.1se,
    n_variables_lambda_1se = nrow(lasso_coef_1se),
    coefficients_lambda_min = lasso_coef
  ),
  auc = list(
    logistic = auc_logistic[c("auc", "ci_lower", "ci_upper")],
    lasso_lambda_min = auc_lasso[c("auc", "ci_lower", "ci_upper")],
    lasso_lambda_1se = auc_lasso_1se[c("auc", "ci_lower", "ci_upper")]
  ),
  paired_delong_lasso_vs_logistic = delong,
  top_800 = list(lasso = top800_lasso, logistic = top800_logistic),
  decile_lift_lasso = lift_table,
  calibration = list(lasso = cal_lasso, logistic = cal_logistic),
  targeting_economics_illustrative = economics,
  logistic_top_coefficients = head(logistic_coef, 20)
)
write_json(summary_list,
           file.path(root, "results", "summary.json"),
           pretty = TRUE, auto_unbox = TRUE, digits = 6)
writeLines(capture.output(sessionInfo()),
           file.path(root, "results", "session_info.txt"))
cat("Wrote results/summary.json, figures and session info.\n")
