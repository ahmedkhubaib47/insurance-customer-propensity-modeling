#!/usr/bin/env Rscript
#' Plain-R tests for the insurance propensity reconstruction.
#' Run from the repository root: Rscript tests/run_tests.R
#' Note: the data-loading test downloads the public benchmark files
#' (or reuses data/raw/ if already present).

suppressPackageStartupMessages({
  library(glmnet)
  library(pROC)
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

n_pass <- 0
check <- function(condition, label) {
  if (!isTRUE(condition)) stop("FAILED: ", label)
  n_pass <<- n_pass + 1
  cat("PASS:", label, "\n")
}

## Real public data: dimensions and positive counts match the benchmark
dat <- load_tic_data(file.path(root, "data", "raw"))
check(nrow(dat$x_train) == 5822 && ncol(dat$x_train) == 85,
      "training set is 5,822 x 85")
check(nrow(dat$x_eval) == 4000 && length(dat$y_eval) == 4000,
      "evaluation set is 4,000 customers")
check(sum(dat$y_eval) == 238, "evaluation positives = 238")
check(feature_group("V1") == "Sociodemographic" &&
        feature_group("V85") == "Product ownership",
      "feature groups assigned correctly")

## Standardisation uses training statistics only
std <- standardise(dat$x_train, dat$x_eval)
check(max(abs(colMeans(std$train))) < 1e-10,
      "standardised training columns have mean 0")

## Models fit and produce valid probabilities
logistic <- fit_logistic(std$train, dat$y_train)
pred_logistic <- predict_logistic(logistic, std$eval)
check(all(pred_logistic >= 0 & pred_logistic <= 1),
      "logistic predictions are probabilities")

lasso <- fit_lasso(dat$x_train, dat$y_train)
pred_lasso <- predict_lasso(lasso, dat$x_eval)
check(all(pred_lasso >= 0 & pred_lasso <= 1),
      "LASSO predictions are probabilities")
coef_tab <- lasso_coefficients(lasso)
check(nrow(coef_tab) > 0 && all(coef_tab$coefficient != 0),
      "LASSO selects a non-empty variable set")

## Evaluation utilities on known answers
y <- c(rep(1, 10), rep(0, 90))
perfect <- c(seq(1, 0.91, length.out = 10), seq(0.5, 0.01, length.out = 90))
check(abs(auc_with_ci(y, perfect)$auc - 1) < 1e-12,
      "AUC = 1 for a perfect ranking")
perf <- top_k_performance(y, perfect, k = 10)
check(perf$positives_captured == 10 && perf$precision_at_k == 1,
      "top-k captures all positives under perfect ranking")
check(abs(perf$random_benchmark_captured - 1) < 1e-12,
      "random benchmark = k * base rate")
lift <- decile_lift(y, perfect)
check(lift$positives[1] == 10 && lift$cumulative_recall[10] == 1,
      "decile lift accounts for all positives")

## Real-data performance sanity: both models beat chance on evaluation AUC
auc_l <- auc_with_ci(dat$y_eval, pred_lasso)
auc_g <- auc_with_ci(dat$y_eval, pred_logistic)
check(auc_l$auc > 0.65 && auc_g$auc > 0.65,
      "both models beat chance on the evaluation set")
delong <- paired_delong(dat$y_eval, pred_lasso, pred_logistic)
check(is.finite(delong$p_value) &&
        delong$p_value >= 0 && delong$p_value <= 1,
      "paired DeLong p-value is valid")
top800 <- top_k_performance(dat$y_eval, pred_lasso, k = 800)
check(top800$positives_captured > top800$random_benchmark_captured,
      "top-800 targeting beats random selection")

cat(sprintf("\nAll %d tests passed.\n", n_pass))
