#!/usr/bin/env Rscript
#' Insurance customer propensity modeling — reconstructed implementation
#'
#' Downloads the public TICDATA2000 benchmark data from UCI and evaluates
#' propensity models on the held-out 4,000-customer evaluation set:
#' logistic regression baseline, cross-validated LASSO, a GAM-style spline
#' logistic variant and probability-averaging ensembles. Analyses include
#' ROC AUC with DeLong intervals and paired tests, decile lift, top-800
#' targeting, probability calibration with Platt/isotonic recalibration
#' (fitted on cross-fitted training predictions only), profit curves under
#' explicit cost/margin scenarios, bootstrap stability of targeting
#' metrics and LASSO coefficients, and cost-weighted threshold analysis.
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
for (f in c("data.R", "modeling.R", "evaluation.R", "calibration.R",
            "profit.R", "bootstrap.R", "thresholds.R", "spline_model.R")) {
  source(file.path(root, "R", f))
}
dir.create(file.path(root, "results", "figures"),
           recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(root, "data", "sample"),
           recursive = TRUE, showWarnings = FALSE)

set.seed(20261214)
started <- proc.time()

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

## GAM-style spline logistic on the LASSO-selected predictor set
spline_vars <- select_spline_variables(dat$x_train, lasso_coef$feature,
                                       min_unique = 8)
spline_fit <- fit_spline_logistic(dat$x_train, dat$y_train,
                                  vars = lasso_coef$feature,
                                  spline_vars = spline_vars, df = 3)
pred_spline <- predict_spline_logistic(spline_fit, dat$x_eval)
cat(sprintf("Spline model: %d predictors (%d spline-expanded, df=3), %d parameters\n",
            length(spline_fit$vars), length(spline_vars),
            spline_fit$n_parameters))

## Ensembles (equal-weight probability averaging)
pred_ensemble2 <- ensemble_probability(list(pred_logistic, pred_lasso))
pred_ensemble3 <- ensemble_probability(
  list(pred_logistic, pred_lasso, pred_spline))

predictions <- list(
  logistic = pred_logistic,
  lasso = pred_lasso,
  lasso_1se = pred_lasso_1se,
  spline = pred_spline,
  ensemble_logistic_lasso = pred_ensemble2,
  ensemble_all = pred_ensemble3
)

## ---- Discrimination: AUC, DeLong, top-800 -----------------------------------
auc_results <- lapply(predictions, function(p) auc_with_ci(dat$y_eval, p))
for (nm in names(auc_results)) {
  a <- auc_results[[nm]]
  cat(sprintf("Eval AUC %-24s %.4f (%.4f-%.4f)\n",
              nm, a$auc, a$ci_lower, a$ci_upper))
}
delong <- paired_delong(dat$y_eval, pred_lasso, pred_logistic)
delong_spline <- paired_delong(dat$y_eval, pred_spline, pred_lasso)
delong_ens2_lasso <- paired_delong(dat$y_eval, pred_ensemble2, pred_lasso)
delong_ens2_logistic <- paired_delong(dat$y_eval, pred_ensemble2,
                                      pred_logistic)
delong_ens3_lasso <- paired_delong(dat$y_eval, pred_ensemble3, pred_lasso)
cat(sprintf("DeLong p: LASSO vs logistic %.4f | spline vs LASSO %.4f | ens2 vs LASSO %.4f | ens2 vs logistic %.4f | ens3 vs LASSO %.4f\n",
            delong$p_value, delong_spline$p_value, delong_ens2_lasso$p_value,
            delong_ens2_logistic$p_value, delong_ens3_lasso$p_value))

top800 <- lapply(predictions,
                 function(p) top_k_performance(dat$y_eval, p, k = 800))
cat(sprintf("Top-800 captures: logistic %d, LASSO %d, spline %d, ensemble2 %d, ensemble3 %d, random benchmark %.1f\n",
            top800$logistic$positives_captured,
            top800$lasso$positives_captured,
            top800$spline$positives_captured,
            top800$ensemble_logistic_lasso$positives_captured,
            top800$ensemble_all$positives_captured,
            top800$lasso$random_benchmark_captured))

lift_table <- decile_lift(dat$y_eval, pred_lasso)
economics <- targeting_economics(top800$lasso)
logistic_coef <- logistic_coefficients(logistic)

model_comparison <- do.call(rbind, lapply(names(predictions), function(nm) {
  p <- predictions[[nm]]
  data.frame(
    model = nm,
    auc = auc_results[[nm]]$auc,
    auc_ci_lower = auc_results[[nm]]$ci_lower,
    auc_ci_upper = auc_results[[nm]]$ci_upper,
    brier = brier_score(dat$y_eval, p),
    log_loss = log_loss(dat$y_eval, p),
    mean_predicted = mean(p),
    top800_captures = top800[[nm]]$positives_captured,
    precision_at_800 = top800[[nm]]$precision_at_k,
    recall_at_800 = top800[[nm]]$recall_at_k,
    row.names = NULL
  )
}))
print(model_comparison, digits = 4)

## ---- Calibration -------------------------------------------------------------
## Recalibrators are fitted on 5-fold cross-fitted training predictions
## (penalty fixed at the full-training lambda.min for the LASSO; spline
## variable set fixed from the full-training LASSO selection) and only then
## applied to evaluation predictions. Evaluation outcomes never fit a
## calibrator.
cat("Cross-fitting training predictions for calibration...\n")
oof_logistic <- cross_fitted_predictions(function(tr, te) {
  s <- standardise(dat$x_train[tr, , drop = FALSE],
                   dat$x_train[te, , drop = FALSE])
  predict_logistic(fit_logistic(s$train, dat$y_train[tr]), s$eval)
}, dat$y_train, k = 5)

lambda_seq <- lasso$lambda.min * exp(seq(log(20), 0, length.out = 20))
oof_lasso <- cross_fitted_predictions(function(tr, te) {
  fit <- glmnet(dat$x_train[tr, , drop = FALSE], dat$y_train[tr],
                family = "binomial", alpha = 1, lambda = lambda_seq)
  as.numeric(predict(fit, newx = dat$x_train[te, , drop = FALSE],
                     s = lasso$lambda.min, type = "response"))
}, dat$y_train, k = 5)

oof_spline <- cross_fitted_predictions(function(tr, te) {
  fit <- fit_spline_logistic(dat$x_train[tr, , drop = FALSE],
                             dat$y_train[tr], vars = lasso_coef$feature,
                             spline_vars = spline_vars, df = 3)
  predict_spline_logistic(fit, dat$x_train[te, , drop = FALSE])
}, dat$y_train, k = 5)

calibrate_model <- function(oof, pred_eval) {
  platt <- fit_platt(oof, dat$y_train)
  isotonic <- fit_isotonic(oof, dat$y_train)
  list(
    platt = platt,
    isotonic = isotonic,
    pred_platt = predict_platt(platt, pred_eval),
    pred_isotonic = predict_isotonic(isotonic, pred_eval),
    oof_brier = brier_score(dat$y_train, oof)
  )
}
cal_logistic <- calibrate_model(oof_logistic, pred_logistic)
cal_lasso <- calibrate_model(oof_lasso, pred_lasso)
cal_spline <- calibrate_model(oof_spline, pred_spline)

calibration_report <- do.call(rbind, list(
  cbind(model = "logistic", recalibration_report(dat$y_eval, list(
    raw = pred_logistic, platt = cal_logistic$pred_platt,
    isotonic = cal_logistic$pred_isotonic))),
  cbind(model = "lasso", recalibration_report(dat$y_eval, list(
    raw = pred_lasso, platt = cal_lasso$pred_platt,
    isotonic = cal_lasso$pred_isotonic))),
  cbind(model = "spline", recalibration_report(dat$y_eval, list(
    raw = pred_spline, platt = cal_spline$pred_platt,
    isotonic = cal_spline$pred_isotonic))),
  cbind(model = "ensemble_logistic_lasso",
        recalibration_report(dat$y_eval, list(raw = pred_ensemble2))),
  cbind(model = "ensemble_all",
        recalibration_report(dat$y_eval, list(raw = pred_ensemble3)))
))
rownames(calibration_report) <- NULL
print(calibration_report, digits = 4)

bins_logistic <- cbind(model = "logistic",
                       calibration_bins(dat$y_eval, pred_logistic))
bins_lasso <- cbind(model = "lasso",
                    calibration_bins(dat$y_eval, pred_lasso))
bins_lasso_platt <- cbind(model = "lasso_platt",
                          calibration_bins(dat$y_eval,
                                           cal_lasso$pred_platt))
calibration_bins_all <- rbind(bins_logistic, bins_lasso, bins_lasso_platt)

## ---- Profit curves / targeting economics -------------------------------------
## Ex-ante expected profit uses Platt-recalibrated LASSO probabilities
## (ranking identical to raw LASSO; levels corrected for decision use).
prob_decision <- cal_lasso$pred_platt
profit_grid <- profit_scenarios(
  dat$y_eval, prob_decision,
  contact_costs = c(1, 2.5, 5, 10, 25),
  margins = c(50, 100, 250),
  reference_depth = 800)
print(profit_grid, digits = 4)
headline_scenarios <- list(
  list(label = "Cheap contact (cost 1, margin 100)", cost = 1, margin = 100),
  list(label = "Base case (cost 5, margin 100)", cost = 5, margin = 100),
  list(label = "High margin (cost 5, margin 250)", cost = 5, margin = 250),
  list(label = "Expensive/low margin (cost 10, margin 50)",
       cost = 10, margin = 50)
)
headline_profit <- do.call(rbind, lapply(headline_scenarios, function(s) {
  curve <- profit_curve(dat$y_eval, prob_decision, s$cost, s$margin)
  opt <- optimal_depth(curve, "expected")
  data.frame(scenario = s$label, contact_cost = s$cost, margin = s$margin,
             breakeven_probability = s$cost / s$margin,
             optimal_depth = opt$depth,
             expected_profit = opt$expected_profit,
             realised_profit = opt$realised_profit,
             buyers_captured = opt$buyers_captured,
             realised_profit_top800 = curve$realised_profit[800],
             expected_profit_top800 = curve$expected_profit[800])
}))

## ---- Bootstrap stability -------------------------------------------------------
cat("Bootstrapping evaluation targeting metrics (B=2000)...\n")
boot_targeting <- bootstrap_targeting(dat$y_eval, pred_lasso, B = 2000,
                                      k = 800)
print(boot_targeting$summary, digits = 4)

cat("Bootstrap LASSO refits for coefficient stability (B=200)...\n")
coef_stability <- lasso_bootstrap_stability(
  dat$x_train, dat$y_train, lambda = lasso$lambda.min, B = 200)
print(head(coef_stability, 15), digits = 3)

## ---- Threshold analysis ---------------------------------------------------------
threshold_table <- threshold_metrics(
  dat$y_eval, prob_decision,
  thresholds = seq(0.01, 0.30, by = 0.01), cost_fp = 5, cost_fn = 95)
cost_scenarios <- list(
  list(label = "Base (FP=5, FN=95)", fp = 5, fn = 95),
  list(label = "Conservative FN (FP=5, FN=20)", fp = 5, fn = 20),
  list(label = "Cheap contact (FP=1, FN=95)", fp = 1, fn = 95)
)
threshold_choices <- lapply(cost_scenarios, function(s) {
  choose_cost_threshold(dat$y_eval, prob_decision, s$fp, s$fn)
})
names(threshold_choices) <- vapply(cost_scenarios, `[[`, "", "label")
threshold_summary <- do.call(rbind, lapply(names(threshold_choices),
  function(nm) {
    ch <- threshold_choices[[nm]]
    data.frame(
      scenario = nm, cost_fp = ch$cost_fp, cost_fn = ch$cost_fn,
      theoretical_threshold = ch$theoretical_threshold,
      n_targeted_at_theoretical = ch$at_theoretical_threshold$n_targeted,
      precision_at_theoretical = ch$at_theoretical_threshold$precision,
      recall_at_theoretical = ch$at_theoretical_threshold$recall,
      f1_at_theoretical = ch$at_theoretical_threshold$f1,
      empirical_optimal_threshold = ch$empirical_optimal$threshold,
      n_targeted_empirical = ch$empirical_optimal$n_targeted,
      expected_cost_theoretical = ch$at_theoretical_threshold$expected_cost,
      expected_cost_empirical_min = ch$empirical_optimal$expected_cost,
      row.names = NULL)
  }))
print(threshold_summary, digits = 4)

## ---- Figures (base graphics, PNG + SVG) -----------------------------------------
save_plot <- function(name, plot_fn, width = 900, height = 650) {
  png(file.path(root, "results", "figures", paste0(name, ".png")),
      width = width, height = height, res = 130)
  plot_fn(); invisible(dev.off())
  svg(file.path(root, "results", "figures", paste0(name, ".svg")),
      width = width / 130, height = height / 130)
  plot_fn(); invisible(dev.off())
}

save_plot("roc_curves", function() {
  plot(auc_results$lasso$roc, col = "steelblue", lwd = 2,
       main = "ROC curves on the evaluation set (4,000 customers)")
  lines(auc_results$logistic$roc, col = "firebrick", lwd = 2)
  lines(auc_results$spline$roc, col = "darkgreen", lwd = 2)
  lines(auc_results$ensemble_all$roc, col = "purple", lwd = 2, lty = 2)
  legend("bottomright",
         c(sprintf("LASSO (AUC %.3f)", auc_results$lasso$auc),
           sprintf("Logistic (AUC %.3f)", auc_results$logistic$auc),
           sprintf("Spline GAM (AUC %.3f)", auc_results$spline$auc),
           sprintf("Ensemble, all three (AUC %.3f)",
                   auc_results$ensemble_all$auc)),
         col = c("steelblue", "firebrick", "darkgreen", "purple"),
         lwd = 2, lty = c(1, 1, 1, 2), bty = "n", cex = 0.85)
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

save_plot("calibration_reliability", function() {
  par(mfrow = c(1, 2), mar = c(4.2, 4.2, 2.5, 1))
  panel <- function(bins, title, bins2 = NULL, label2 = NULL) {
    lim <- range(c(bins$mean_predicted, bins$observed_rate,
                   if (!is.null(bins2)) bins2$observed_rate), na.rm = TRUE)
    lim <- c(0, max(lim) * 1.15)
    plot(bins$mean_predicted, bins$observed_rate, pch = 19,
         col = "steelblue", xlim = lim, ylim = lim,
         xlab = "Mean predicted probability (bin)",
         ylab = "Observed response rate (bin)", main = title)
    segments(bins$mean_predicted,
             pmax(0, bins$observed_rate - 1.96 * bins$observed_se),
             bins$mean_predicted,
             bins$observed_rate + 1.96 * bins$observed_se,
             col = "steelblue")
    if (!is.null(bins2)) {
      points(bins2$mean_predicted, bins2$observed_rate, pch = 17,
             col = "darkgreen")
      segments(bins2$mean_predicted,
               pmax(0, bins2$observed_rate - 1.96 * bins2$observed_se),
               bins2$mean_predicted,
               bins2$observed_rate + 1.96 * bins2$observed_se,
               col = "darkgreen")
      legend("topleft", c("Raw", label2), pch = c(19, 17),
             col = c("steelblue", "darkgreen"), bty = "n", cex = 0.85)
    }
    abline(0, 1, col = "firebrick", lty = 2)
  }
  panel(bins_logistic, "Logistic reliability")
  panel(bins_lasso, "LASSO reliability",
        bins_lasso_platt, "Platt recalibrated")
})

save_plot("profit_curves", function() {
  cols <- c("steelblue", "firebrick", "darkgreen", "purple")
  curves <- lapply(headline_scenarios, function(s)
    profit_curve(dat$y_eval, prob_decision, s$cost, s$margin))
  thin <- seq(1, length(dat$y_eval), by = 10)
  ylim <- range(vapply(curves, function(cv)
    range(cv$expected_profit, cv$realised_profit), numeric(2)))
  plot(curves[[1]]$depth[thin], curves[[1]]$expected_profit[thin],
       type = "l", col = cols[1], lwd = 2, ylim = ylim,
       xlab = "Customers targeted (descending probability)",
       ylab = "Profit (currency units, assumed economics)",
       main = "Profit vs targeting depth (LASSO ranking)")
  for (i in seq_along(curves)) {
    lines(curves[[i]]$depth[thin], curves[[i]]$expected_profit[thin],
          col = cols[i], lwd = 2)
    lines(curves[[i]]$depth[thin], curves[[i]]$realised_profit[thin],
          col = cols[i], lwd = 1, lty = 3)
    opt <- optimal_depth(curves[[i]], "expected")
    points(opt$depth, opt$expected_profit, pch = 19, col = cols[i])
  }
  abline(h = 0, col = "grey40", lty = 2)
  abline(v = 800, col = "grey40", lty = 2)
  text(820, ylim[2] * 0.92, "top-800 rule", cex = 0.8, adj = 0)
  legend("bottomleft",
         c(vapply(headline_scenarios, `[[`, "", "label"),
           "solid = expected (ex ante)", "dotted = realised (ex post)",
           "dot = expected-profit optimum"),
         col = c(cols, "black", "black", "black"),
         lwd = c(rep(2, 4), 2, 1, NA), lty = c(rep(1, 4), 1, 3, NA),
         pch = c(rep(NA, 6), 19), bty = "n", cex = 0.75)
})

save_plot("bootstrap_stability", function() {
  par(mfrow = c(1, 2), mar = c(4.2, 4.2, 2.5, 1))
  reps <- boot_targeting$replicates
  hist(reps[, "top_decile_lift"], breaks = 40, col = "steelblue",
       border = "white", xlab = "Top-decile lift",
       main = "Top-decile lift (B=2000)")
  abline(v = boot_targeting$point_estimates[["top_decile_lift"]],
         col = "firebrick", lwd = 2)
  ci <- boot_targeting$summary[
    boot_targeting$summary$metric == "top_decile_lift", ]
  abline(v = c(ci$ci_lower, ci$ci_upper), col = "firebrick", lty = 2)
  hist(reps[, "top_k_captures"], breaks = 40, col = "steelblue",
       border = "white", xlab = "Buyers captured in top 800",
       main = "Top-800 captures (B=2000)")
  abline(v = boot_targeting$point_estimates[["top_k_captures"]],
         col = "firebrick", lwd = 2)
  ci2 <- boot_targeting$summary[
    boot_targeting$summary$metric == "top_k_captures", ]
  abline(v = c(ci2$ci_lower, ci2$ci_upper), col = "firebrick", lty = 2)
})

save_plot("coefficient_stability", function() {
  top <- head(coef_stability, 25)
  top <- top[order(top$inclusion_frequency), ]
  barplot(top$inclusion_frequency * 100, names.arg = top$feature,
          horiz = TRUE, las = 1, cex.names = 0.75, xlim = c(0, 100),
          col = ifelse(top$full_sample_coefficient >= 0,
                       "steelblue", "firebrick"),
          border = "white",
          xlab = "Inclusion frequency across bootstrap refits (%)",
          main = "LASSO variable stability (B=200, fixed lambda.min)")
  legend("bottomright", c("Positive full-sample coef.",
                          "Negative full-sample coef."),
         fill = c("steelblue", "firebrick"), border = "white",
         bty = "n", cex = 0.8)
})

save_plot("threshold_metrics", function() {
  par(mfrow = c(1, 2), mar = c(4.2, 4.2, 2.5, 1))
  tt <- threshold_table
  plot(tt$threshold, tt$precision, type = "b", pch = 19,
       col = "steelblue", ylim = c(0, max(tt$precision, tt$recall,
                                          tt$f1, na.rm = TRUE) * 1.1),
       xlab = "Probability threshold (target if p >= t)",
       ylab = "Metric", main = "Precision / recall / F1")
  lines(tt$threshold, tt$recall, type = "b", pch = 17, col = "firebrick")
  lines(tt$threshold, tt$f1, type = "b", pch = 15, col = "darkgreen")
  abline(v = 5 / 100, col = "grey40", lty = 2)
  legend("topright", c("Precision", "Recall", "F1",
                       "Cost-optimal t = 0.05"),
         col = c("steelblue", "firebrick", "darkgreen", "grey40"),
         pch = c(19, 17, 15, NA), lty = c(1, 1, 1, 2), bty = "n",
         cex = 0.8)
  ch <- threshold_choices[[1]]$grid
  keep <- ch$threshold <= 0.30
  plot(ch$threshold[keep], ch$expected_cost[keep], type = "l",
       col = "steelblue", lwd = 2,
       xlab = "Probability threshold",
       ylab = "Total error cost (FP=5, FN=95)",
       main = "Cost-weighted choice")
  abline(v = threshold_choices[[1]]$theoretical_threshold,
         col = "grey40", lty = 2)
  points(threshold_choices[[1]]$empirical_optimal$threshold,
         threshold_choices[[1]]$empirical_optimal$expected_cost,
         pch = 19, col = "firebrick")
  legend("topright", c("Error cost", "Theoretical t = 0.05",
                       "Empirical minimum"),
         col = c("steelblue", "grey40", "firebrick"),
         lty = c(1, 2, NA), pch = c(NA, NA, 19), bty = "n", cex = 0.8)
})

## ---- Machine-readable outputs -----------------------------------------------------
write.csv(model_comparison,
          file.path(root, "results", "model_comparison.csv"),
          row.names = FALSE)
write.csv(calibration_report,
          file.path(root, "results", "calibration_report.csv"),
          row.names = FALSE)
write.csv(calibration_bins_all,
          file.path(root, "results", "calibration_bins.csv"),
          row.names = FALSE)
write.csv(profit_grid, file.path(root, "results", "profit_scenarios.csv"),
          row.names = FALSE)
write.csv(headline_profit,
          file.path(root, "results", "profit_headline_scenarios.csv"),
          row.names = FALSE)
write.csv(boot_targeting$summary,
          file.path(root, "results", "bootstrap_targeting.csv"),
          row.names = FALSE)
write.csv(coef_stability,
          file.path(root, "results", "coefficient_stability.csv"),
          row.names = FALSE)
write.csv(threshold_table,
          file.path(root, "results", "threshold_metrics.csv"),
          row.names = FALSE)
write.csv(threshold_summary,
          file.path(root, "results", "threshold_summary.csv"),
          row.names = FALSE)
write.csv(lift_table, file.path(root, "results", "decile_lift.csv"),
          row.names = FALSE)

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
  spline_model = list(
    variables = spline_fit$vars,
    spline_variables = spline_vars,
    linear_variables = spline_fit$linear_vars,
    spline_df = spline_fit$df,
    n_parameters = spline_fit$n_parameters
  ),
  auc = c(lapply(auc_results, function(a)
            a[c("auc", "ci_lower", "ci_upper")]),
          list(lasso_lambda_min =
                 auc_results$lasso[c("auc", "ci_lower", "ci_upper")],
               lasso_lambda_1se =
                 auc_results$lasso_1se[c("auc", "ci_lower", "ci_upper")])),
  paired_delong_lasso_vs_logistic = delong,
  paired_delong = list(
    lasso_vs_logistic = delong,
    spline_vs_lasso = delong_spline,
    ensemble_logistic_lasso_vs_lasso = delong_ens2_lasso,
    ensemble_logistic_lasso_vs_logistic = delong_ens2_logistic,
    ensemble_all_vs_lasso = delong_ens3_lasso
  ),
  model_comparison = model_comparison,
  top_800 = top800,
  decile_lift_lasso = lift_table,
  calibration = list(
    method = paste(
      "Platt and isotonic recalibrators fitted on 5-fold cross-fitted",
      "training predictions only (LASSO penalty fixed at lambda.min;",
      "spline variable set fixed from full-training LASSO selection),",
      "then applied to evaluation predictions."),
    report = calibration_report,
    bins = calibration_bins_all,
    platt_parameters = list(
      logistic = list(intercept = cal_logistic$platt$intercept,
                      slope = cal_logistic$platt$slope),
      lasso = list(intercept = cal_lasso$platt$intercept,
                   slope = cal_lasso$platt$slope),
      spline = list(intercept = cal_spline$platt$intercept,
                    slope = cal_spline$platt$slope)
    ),
    isotonic_blocks = list(
      logistic = cal_logistic$isotonic$n_blocks,
      lasso = cal_lasso$isotonic$n_blocks,
      spline = cal_spline$isotonic$n_blocks
    ),
    oof_brier_train = list(logistic = cal_logistic$oof_brier,
                           lasso = cal_lasso$oof_brier,
                           spline = cal_spline$oof_brier)
  ),
  profit = list(
    assumptions = paste(
      "Contact cost and policy margin are stated assumptions, not",
      "estimates. Ex-ante expected profit uses Platt-recalibrated LASSO",
      "probabilities; realised profit uses actual evaluation buyers."),
    headline_scenarios = headline_profit,
    sensitivity_grid = profit_grid
  ),
  bootstrap = list(
    targeting = list(
      method = paste(
        "Evaluation-set bootstrap (scores fixed, B=2000); conditions on",
        "the fitted model."),
      summary = boot_targeting$summary
    ),
    coefficient_stability = list(
      method = paste(
        "Training-set bootstrap refits of the LASSO at fixed lambda.min",
        "(B=200); penalty-selection variability excluded."),
      table = coef_stability
    )
  ),
  thresholds = list(
    probabilities = "Platt-recalibrated LASSO probabilities.",
    metrics = threshold_table,
    cost_scenarios = threshold_summary
  ),
  targeting_economics_illustrative = economics,
  logistic_top_coefficients = head(logistic_coef, 20)
)
write_json(summary_list,
           file.path(root, "results", "summary.json"),
           pretty = TRUE, auto_unbox = TRUE, digits = 6)
writeLines(capture.output(sessionInfo()),
           file.path(root, "results", "session_info.txt"))
cat(sprintf("Wrote results/summary.json, CSV tables, figures and session info (%.1f s).\n",
            unname((proc.time() - started)["elapsed"])))
