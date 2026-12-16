#' Probability calibration: reliability bins, Platt scaling, isotonic
#' regression (pool-adjacent-violators), and proper scoring rules
#'
#' Ranking metrics (AUC, lift) say nothing about whether a predicted
#' probability of 0.20 actually materialises 20% of the time. Calibration
#' matters here because targeting economics use the probabilities directly:
#' a customer is worth contacting only if p * margin exceeds contact cost.
#'
#' Recalibrators are fitted on cross-fitted (out-of-fold) predictions from
#' the training set only, then applied to the evaluation set. The
#' evaluation outcomes are never used to fit a calibrator.

#' Clip probabilities away from 0 and 1 for logit / log-loss stability.
clip_prob <- function(p, eps = 1e-15) {
  pmin(pmax(p, eps), 1 - eps)
}

#' Brier score (mean squared probability error; lower is better).
brier_score <- function(y, p) {
  mean((y - p)^2)
}

#' Log-loss (negative log-likelihood per observation; lower is better).
log_loss <- function(y, p) {
  p <- clip_prob(p)
  -mean(y * log(p) + (1 - y) * log(1 - p))
}

#' Reliability-diagram bins: equal-count groups ordered by predicted
#' probability, with mean predicted vs observed event rate per bin.
#'
#' @param y Binary outcomes.
#' @param p Predicted probabilities.
#' @param n_bins Number of equal-count bins.
#' @return Data frame with one row per bin.
calibration_bins <- function(y, p, n_bins = 10) {
  n <- length(y)
  ord <- order(p)
  y_sorted <- y[ord]
  p_sorted <- p[ord]
  bin <- ceiling(seq_len(n) / n * n_bins)
  rows <- lapply(seq_len(n_bins), function(b) {
    idx <- bin == b
    observed <- mean(y_sorted[idx])
    data.frame(
      bin = b,
      n = sum(idx),
      positives = sum(y_sorted[idx]),
      mean_predicted = mean(p_sorted[idx]),
      min_predicted = min(p_sorted[idx]),
      max_predicted = max(p_sorted[idx]),
      observed_rate = observed,
      observed_se = sqrt(observed * (1 - observed) / sum(idx))
    )
  })
  do.call(rbind, rows)
}

#' Calibration intercept and slope (Cox / Steyerberg recalibration model).
#'
#' Fits logit(P(y=1)) = a + b * logit(p). Perfect calibration implies
#' intercept a = 0 and slope b = 1; b < 1 indicates overfitting (predictions
#' too extreme), b > 1 predictions too timid. The intercept-only model with
#' the logit as offset measures calibration-in-the-large.
calibration_intercept_slope <- function(y, p) {
  lp <- qlogis(clip_prob(p))
  slope_fit <- suppressWarnings(glm(y ~ lp, family = binomial()))
  intercept_fit <- suppressWarnings(
    glm(y ~ offset(lp), family = binomial()))
  list(
    intercept = unname(coef(slope_fit)[1]),
    slope = unname(coef(slope_fit)[2]),
    calibration_in_the_large = unname(coef(intercept_fit)[1])
  )
}

#' Weighted pool-adjacent-violators algorithm (PAVA).
#'
#' Computes the non-decreasing sequence closest (weighted least squares) to
#' `y`, where `y` is assumed already ordered by the predictor. Adjacent
#' blocks whose means violate monotonicity are pooled and averaged.
#'
#' @param y Numeric values ordered by increasing predictor.
#' @param w Positive weights (e.g. block sizes).
#' @return Fitted non-decreasing values, same length as `y`.
pava <- function(y, w = rep(1, length(y))) {
  stopifnot(length(y) == length(w), all(w > 0))
  n <- length(y)
  if (n == 0) return(numeric(0))
  # Stack of blocks, each summarised by total weight and weighted mean.
  block_weight <- numeric(0)
  block_value <- numeric(0)
  block_size <- integer(0)
  for (i in seq_len(n)) {
    block_weight <- c(block_weight, w[i])
    block_value <- c(block_value, y[i])
    block_size <- c(block_size, 1L)
    # Pool backwards while the last two block means decrease.
    while (length(block_value) >= 2 &&
           block_value[length(block_value) - 1] >
             block_value[length(block_value)]) {
      k <- length(block_value)
      pooled_w <- block_weight[k - 1] + block_weight[k]
      pooled_v <- (block_weight[k - 1] * block_value[k - 1] +
                     block_weight[k] * block_value[k]) / pooled_w
      block_weight <- c(block_weight[seq_len(k - 2)], pooled_w)
      block_value <- c(block_value[seq_len(k - 2)], pooled_v)
      block_size <- c(block_size[seq_len(k - 2)],
                      block_size[k - 1] + block_size[k])
    }
  }
  rep(block_value, times = block_size)
}

#' Fit isotonic regression of outcomes on scores (PAVA step function).
#'
#' @param score Training scores (higher = more likely positive).
#' @param y Binary training outcomes.
#' @return Object with block upper score thresholds and block values.
fit_isotonic <- function(score, y) {
  ord <- order(score)
  score_sorted <- score[ord]
  fitted <- pava(as.numeric(y[ord]))
  # Compress consecutive equal fitted values into blocks.
  block_end <- which(c(diff(fitted) != 0, TRUE))
  structure(
    list(thresholds = score_sorted[block_end],
         values = fitted[block_end],
         n_blocks = length(block_end)),
    class = "isotonic_calibrator"
  )
}

#' Apply a fitted isotonic calibrator to new scores.
#'
#' Scores below the first block threshold take the first block value and
#' scores above the last threshold take the last block value (flat
#' extrapolation), so predictions always lie in [0, 1] and are
#' non-decreasing in the score.
predict_isotonic <- function(fit, new_score) {
  breaks <- fit$thresholds[-length(fit$thresholds)]
  idx <- findInterval(new_score, breaks, left.open = TRUE) + 1L
  fit$values[idx]
}

#' Fit Platt scaling: logistic regression of outcomes on logit(score).
#'
#' Platt scaling can correct systematic over- or under-confidence with two
#' parameters; unlike isotonic regression it preserves the ranking exactly
#' and extrapolates smoothly, at the cost of a parametric shape assumption.
fit_platt <- function(score, y) {
  lp <- qlogis(clip_prob(score))
  model <- suppressWarnings(glm(y ~ lp, family = binomial()))
  structure(list(model = model,
                 intercept = unname(coef(model)[1]),
                 slope = unname(coef(model)[2])),
            class = "platt_calibrator")
}

#' Apply a fitted Platt calibrator to new scores.
predict_platt <- function(fit, new_score) {
  lp <- qlogis(clip_prob(new_score))
  as.numeric(plogis(fit$intercept + fit$slope * lp))
}

#' Stratified fold assignment preserving the positive rate in each fold.
stratified_folds <- function(y, k = 5, seed = 20261215) {
  set.seed(seed)
  fold <- integer(length(y))
  for (cls in sort(unique(y))) {
    idx <- sample(which(y == cls))
    fold[idx] <- rep(seq_len(k), length.out = length(idx))
  }
  fold
}

#' Cross-fitted (out-of-fold) predictions on the training set.
#'
#' @param fit_predict Function(train_idx, test_idx) returning predicted
#'   probabilities for the test rows, fitting only on the training rows.
#' @param y Training outcomes (used for stratification).
#' @param k Number of folds.
#' @param seed Fold-assignment seed.
#' @return Out-of-fold predicted probability for every training row.
cross_fitted_predictions <- function(fit_predict, y, k = 5,
                                     seed = 20261215) {
  fold <- stratified_folds(y, k = k, seed = seed)
  oof <- numeric(length(y))
  for (f in seq_len(k)) {
    test_idx <- which(fold == f)
    train_idx <- which(fold != f)
    oof[test_idx] <- fit_predict(train_idx, test_idx)
  }
  oof
}

#' Calibration report for raw and recalibrated probabilities on held-out data.
#'
#' @param y Held-out binary outcomes.
#' @param variants Named list of probability vectors (e.g. raw, Platt,
#'   isotonic), all aligned with `y`.
#' @return Data frame with Brier score, log-loss, mean prediction and
#'   calibration intercept/slope per variant.
recalibration_report <- function(y, variants) {
  rows <- lapply(names(variants), function(nm) {
    p <- variants[[nm]]
    cs <- calibration_intercept_slope(y, p)
    data.frame(
      variant = nm,
      brier = brier_score(y, p),
      log_loss = log_loss(y, p),
      mean_predicted = mean(p),
      observed_rate = mean(y),
      calibration_intercept = cs$intercept,
      calibration_slope = cs$slope,
      calibration_in_the_large = cs$calibration_in_the_large,
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, rows)
}
