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
for (f in c("data.R", "modeling.R", "evaluation.R", "calibration.R",
            "profit.R", "bootstrap.R", "thresholds.R", "spline_model.R")) {
  source(file.path(root, "R", f))
}

n_pass <- 0
check <- function(condition, label) {
  if (!isTRUE(condition)) stop("FAILED: ", label)
  n_pass <<- n_pass + 1
  cat("PASS:", label, "\n")
}
near <- function(a, b, tol = 1e-9) isTRUE(all.equal(a, b, tolerance = tol))

## ---- Real public data -----------------------------------------------------
dat <- load_tic_data(file.path(root, "data", "raw"))
check(nrow(dat$x_train) == 5822 && ncol(dat$x_train) == 85,
      "training set is 5,822 x 85")
check(nrow(dat$x_eval) == 4000 && length(dat$y_eval) == 4000,
      "evaluation set is 4,000 customers")
check(sum(dat$y_eval) == 238, "evaluation positives = 238")
check(sum(dat$y_train) == 348, "training positives = 348")
check(feature_group("V1") == "Sociodemographic" &&
        feature_group("V85") == "Product ownership",
      "feature groups assigned correctly")

## Standardisation uses training statistics only
std <- standardise(dat$x_train, dat$x_eval)
check(max(abs(colMeans(std$train))) < 1e-10,
      "standardised training columns have mean 0")
check(max(abs(apply(std$train, 2, sd) - 1)) < 1e-10,
      "standardised training columns have SD 1")

## ---- Models fit and produce valid probabilities -----------------------------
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

## Spline GAM variant
spline_vars <- select_spline_variables(dat$x_train, coef_tab$feature,
                                       min_unique = 8)
check(length(spline_vars) > 0 && all(spline_vars %in% coef_tab$feature),
      "spline variables are a subset of the LASSO-selected set")
spline_fit <- fit_spline_logistic(dat$x_train, dat$y_train,
                                  vars = coef_tab$feature,
                                  spline_vars = spline_vars, df = 3)
pred_spline <- predict_spline_logistic(spline_fit, dat$x_eval)
check(all(pred_spline >= 0 & pred_spline <= 1) &&
        all(is.finite(pred_spline)),
      "spline model predictions are finite probabilities")
check(spline_fit$n_parameters ==
        1 + sum(spline_fit$spline_df_per_var) +
          length(spline_fit$linear_vars),
      "spline parameter count = 1 + spline df + linear vars")
check(near(spline_knots(c(rep(0, 90), 1:10), df = 3), c(1, 2)),
      "spline knots avoid the boundary for concentrated predictors")
knots_ok <- all(vapply(spline_vars, function(v) {
  k <- spline_fit$knots[[v]]
  length(k) == 0 || all(k > min(dat$x_train[, v]) &
                          k < max(dat$x_train[, v]))
}, logical(1)))
check(knots_ok, "all spline interior knots lie inside the data range")

## Ensemble
ens2 <- ensemble_probability(list(pred_logistic, pred_lasso))
ens3 <- ensemble_probability(list(pred_logistic, pred_lasso, pred_spline))
check(all(ens2 >= 0 & ens2 <= 1) && all(ens3 >= 0 & ens3 <= 1),
      "ensemble probabilities lie in [0, 1]")
check(near(ens2, (pred_logistic + pred_lasso) / 2),
      "equal-weight ensemble is the component average")
w_ens <- ensemble_probability(list(c(0, 1), c(1, 0)), weights = c(3, 1))
check(near(w_ens, c(0.25, 0.75)), "weighted ensemble normalises weights")

## ---- Evaluation utilities on known answers -----------------------------------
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
check(near(brier_score(c(1, 0), c(1, 0)), 0) &&
        near(brier_score(c(1, 0), c(0.5, 0.5)), 0.25),
      "Brier score matches known values")
check(near(log_loss(c(1, 0), c(0.5, 0.5)), log(2)),
      "log-loss at p=0.5 equals log(2)")

## ---- PAVA / isotonic regression on known examples ------------------------------
check(near(pava(c(1, 3, 2, 4)), c(1, 2.5, 2.5, 4)),
      "PAVA pools a single adjacent violation")
check(near(pava(c(3, 2, 1)), c(2, 2, 2)),
      "PAVA pools a fully decreasing sequence to its mean")
check(near(pava(c(1, 2, 3, 4)), c(1, 2, 3, 4)),
      "PAVA leaves a monotone sequence unchanged")
check(near(pava(c(0, 1), w = c(3, 1)), c(0, 1)) &&
        near(pava(c(1, 0), w = c(3, 1)), c(0.75, 0.75)),
      "weighted PAVA uses block weights")
set.seed(1)
rand_y <- rnorm(200)
pava_fit <- pava(rand_y)
check(all(diff(pava_fit) >= -1e-12), "PAVA output is non-decreasing")
check(near(mean(pava_fit), mean(rand_y)),
      "PAVA preserves the overall mean")

iso <- fit_isotonic(score = c(0.1, 0.2, 0.3, 0.4), y = c(0, 1, 0, 1))
check(near(predict_isotonic(iso, c(0.1, 0.2, 0.3, 0.4)),
           c(0, 0.5, 0.5, 1)),
      "isotonic fit reproduces PAVA block values")
iso_pred <- predict_isotonic(iso, c(-1, 0.25, 2))
check(all(iso_pred >= 0 & iso_pred <= 1) && all(diff(iso_pred) >= 0),
      "isotonic prediction is monotone, in [0,1], flat outside range")

## ---- Platt scaling on simulated miscalibrated data ------------------------------
set.seed(42)
n_sim <- 4000
true_p <- plogis(rnorm(n_sim, mean = -2, sd = 1))
y_sim <- rbinom(n_sim, 1, true_p)
# Systematically over-confident scores: logit stretched by 2.5.
miscal <- plogis(2.5 * qlogis(true_p))
idx_cal <- seq_len(n_sim / 2)
idx_test <- setdiff(seq_len(n_sim), idx_cal)
platt_sim <- fit_platt(miscal[idx_cal], y_sim[idx_cal])
platt_pred <- predict_platt(platt_sim, miscal[idx_test])
check(platt_sim$slope < 1,
      "Platt slope < 1 corrects over-confident scores")
check(brier_score(y_sim[idx_test], platt_pred) <
        brier_score(y_sim[idx_test], miscal[idx_test]),
      "Platt scaling improves Brier score on miscalibrated data")
check(log_loss(y_sim[idx_test], platt_pred) <
        log_loss(y_sim[idx_test], miscal[idx_test]),
      "Platt scaling improves log-loss on miscalibrated data")
iso_sim <- fit_isotonic(miscal[idx_cal], y_sim[idx_cal])
iso_pred_sim <- predict_isotonic(iso_sim, miscal[idx_test])
check(brier_score(y_sim[idx_test], iso_pred_sim) <
        brier_score(y_sim[idx_test], miscal[idx_test]),
      "isotonic recalibration improves Brier score on miscalibrated data")
check(all(diff(predict_platt(platt_sim, seq(0.01, 0.99, by = 0.01))) > 0),
      "Platt prediction is strictly increasing in the score")

## Calibration bins and intercept/slope
bins <- calibration_bins(dat$y_eval, pred_lasso, n_bins = 10)
check(nrow(bins) == 10 && sum(bins$n) == 4000 &&
        sum(bins$positives) == 238,
      "calibration bins partition the evaluation set")
check(all(diff(bins$mean_predicted) > 0),
      "calibration bin mean predictions increase across bins")
cs_perfect <- calibration_intercept_slope(
  y_sim, true_p)
check(abs(cs_perfect$slope - 1) < 0.35 && abs(cs_perfect$intercept) < 0.35,
      "calibration intercept/slope near 0/1 for true probabilities")
folds <- stratified_folds(dat$y_train, k = 5, seed = 7)
check(all(table(folds) > 0) &&
        max(abs(tapply(dat$y_train, folds, mean) - mean(dat$y_train))) < 0.01,
      "stratified folds preserve the positive rate")

## ---- Profit curve arithmetic on toy data -----------------------------------------
toy_y <- c(1, 0, 1, 0)
toy_p <- c(0.9, 0.8, 0.2, 0.1)
curve <- profit_curve(toy_y, toy_p, contact_cost = 5, margin = 100)
check(near(curve$realised_profit, c(95, 90, 185, 180)),
      "realised profit curve arithmetic is correct")
check(near(curve$expected_profit, c(85, 160, 175, 180)),
      "expected profit curve arithmetic is correct")
check(optimal_depth(curve, "expected")$depth == 4 &&
        optimal_depth(curve, "realised")$depth == 3,
      "optimal depth differs between expected and realised bases")
curve_expensive <- profit_curve(toy_y, toy_p, contact_cost = 60,
                                margin = 100)
check(optimal_depth(curve_expensive, "expected")$depth == 2,
      "higher contact cost shrinks the optimal targeting depth")
scen <- profit_scenarios(dat$y_eval, pred_lasso,
                         contact_costs = c(1, 25), margins = c(50, 250))
check(nrow(scen) == 4 &&
        scen$optimal_depth_expected[scen$contact_cost == 1 &
                                      scen$margin == 250] >=
          scen$optimal_depth_expected[scen$contact_cost == 25 &
                                        scen$margin == 50],
      "profit sensitivity grid is monotone in cost/margin")

## ---- Threshold metrics on toy confusion counts -----------------------------------
tm <- threshold_metrics(y = c(1, 1, 0, 0), prob = c(0.9, 0.4, 0.6, 0.1),
                        thresholds = 0.5, cost_fp = 5, cost_fn = 95)
check(tm$tp == 1 && tm$fp == 1 && tm$fn == 1 && tm$tn == 1,
      "threshold confusion counts are correct")
check(near(tm$precision, 0.5) && near(tm$recall, 0.5) &&
        near(tm$f1, 0.5),
      "precision/recall/F1 match toy confusion counts")
check(near(tm$expected_cost, 5 + 95),
      "cost-weighted error total matches toy counts")
choice <- choose_cost_threshold(dat$y_eval, pred_lasso,
                                cost_fp = 5, cost_fn = 95)
check(near(choice$theoretical_threshold, 0.05),
      "theoretical cost-optimal threshold = c_fp/(c_fp+c_fn)")
check(choice$empirical_optimal$expected_cost <=
        choice$at_theoretical_threshold$expected_cost + 1e-9,
      "empirical cost minimum is no worse than the theoretical threshold")

## ---- Bootstrap ----------------------------------------------------------------------
boot <- bootstrap_targeting(dat$y_eval, pred_lasso, B = 500, k = 800,
                            seed = 99)
bs <- boot$summary
check(all(bs$ci_lower <= bs$estimate & bs$estimate <= bs$ci_upper),
      "bootstrap CIs contain the point estimates")
check(bs$ci_lower[bs$metric == "top_decile_lift"] > 1,
      "top-decile lift CI excludes the no-skill value 1")
check(near(boot$point_estimates[["top_k_captures"]],
           top_k_performance(dat$y_eval, pred_lasso, 800)$positives_captured),
      "bootstrap point estimate matches top-800 captures")

stab <- lasso_bootstrap_stability(dat$x_train, dat$y_train,
                                  lambda = lasso$lambda.min, B = 25,
                                  seed = 99)
check(nrow(stab) == 85 &&
        all(stab$inclusion_frequency >= 0 &
              stab$inclusion_frequency <= 1),
      "coefficient stability table covers all 85 variables")
check(all(stab$sign_stability[!is.na(stab$sign_stability)] >= 0.5),
      "sign stability is at least the majority-sign share")
top_var <- coef_tab$feature[1]
check(stab$inclusion_frequency[stab$feature == top_var] > 0.8,
      "strongest LASSO variable is stably included under bootstrap")

## ---- Real-data performance sanity ------------------------------------------------------
auc_l <- auc_with_ci(dat$y_eval, pred_lasso)
auc_g <- auc_with_ci(dat$y_eval, pred_logistic)
auc_s <- auc_with_ci(dat$y_eval, pred_spline)
auc_e <- auc_with_ci(dat$y_eval, ens3)
check(auc_l$auc > 0.65 && auc_g$auc > 0.65 && auc_s$auc > 0.65 &&
        auc_e$auc > 0.65,
      "all models beat chance on the evaluation set")
delong <- paired_delong(dat$y_eval, pred_lasso, pred_logistic)
check(is.finite(delong$p_value) &&
        delong$p_value >= 0 && delong$p_value <= 1,
      "paired DeLong p-value is valid")
top800 <- top_k_performance(dat$y_eval, pred_lasso, k = 800)
check(top800$positives_captured > top800$random_benchmark_captured,
      "top-800 targeting beats random selection")

cat(sprintf("\nAll %d tests passed.\n", n_pass))
