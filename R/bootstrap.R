#' Bootstrap stability: targeting-metric uncertainty and LASSO
#' coefficient stability
#'
#' Two distinct resampling exercises:
#' \itemize{
#'   \item Evaluation-set bootstrap: resample evaluation customers with
#'     replacement (scores fixed) to quantify sampling uncertainty in
#'     top-decile lift and top-800 captures. This conditions on the fitted
#'     model; it does not capture model-refitting variability.
#'   \item Training-set bootstrap refits of the LASSO at the fixed
#'     cross-validated penalty, giving variable inclusion frequencies and
#'     sign stability. Fixing lambda isolates coefficient/selection
#'     variability from penalty-selection variability, which is stated
#'     wherever these numbers are reported.
#' }

#' Percentile confidence interval and standard error from bootstrap
#' replicates.
bootstrap_ci <- function(replicates, level = 0.95) {
  alpha <- (1 - level) / 2
  c(lower = unname(quantile(replicates, alpha)),
    upper = unname(quantile(replicates, 1 - alpha)),
    se = sd(replicates))
}

#' Bootstrap distribution of targeting metrics on the evaluation set.
#'
#' @param y Binary evaluation outcomes.
#' @param score Model scores aligned with `y`.
#' @param B Number of bootstrap replicates.
#' @param k Reference contact budget (800).
#' @param seed Random seed.
#' @return List with point estimates, replicate matrix and CI summary.
bootstrap_targeting <- function(y, score, B = 2000, k = 800,
                                seed = 20261215) {
  n <- length(y)
  decile_size <- floor(n / 10)
  metrics <- function(yy, ss) {
    ord <- order(ss, decreasing = TRUE)
    y_ranked <- yy[ord]
    base <- mean(yy)
    c(
      top_decile_lift = mean(y_ranked[seq_len(decile_size)]) / base,
      top_decile_response = mean(y_ranked[seq_len(decile_size)]),
      top_k_captures = sum(y_ranked[seq_len(k)]),
      top_k_precision = mean(y_ranked[seq_len(k)]),
      top_k_lift = mean(y_ranked[seq_len(k)]) / base
    )
  }
  point <- metrics(y, score)
  set.seed(seed)
  replicates <- matrix(NA_real_, nrow = B, ncol = length(point),
                       dimnames = list(NULL, names(point)))
  for (b in seq_len(B)) {
    idx <- sample.int(n, n, replace = TRUE)
    replicates[b, ] <- metrics(y[idx], score[idx])
  }
  summary_rows <- lapply(names(point), function(nm) {
    ci <- bootstrap_ci(replicates[, nm])
    data.frame(metric = nm, estimate = point[[nm]],
               ci_lower = ci[["lower"]], ci_upper = ci[["upper"]],
               bootstrap_se = ci[["se"]], row.names = NULL)
  })
  list(point_estimates = point, replicates = replicates,
       summary = do.call(rbind, summary_rows), B = B, k = k)
}

#' Bootstrap refits of the LASSO at a fixed penalty.
#'
#' @param x Training predictor matrix.
#' @param y Binary training target.
#' @param lambda Fixed penalty (the full-sample cross-validated lambda.min).
#' @param B Number of bootstrap refits.
#' @param seed Random seed.
#' @return Data frame per variable: full-sample coefficient, inclusion
#'   frequency, sign stability (share of inclusions whose sign matches the
#'   full-sample sign; for variables excluded in the full sample, share of
#'   inclusions with the majority sign), and coefficient distribution
#'   summaries across refits.
lasso_bootstrap_stability <- function(x, y, lambda, B = 200,
                                      seed = 20261215) {
  # A decreasing lambda sequence ending at the target penalty keeps
  # glmnet's warm starts while extracting coefficients at exactly `lambda`.
  # Bootstrap resamples can occasionally fail to converge on a short
  # sequence (duplicated rows, near-separation); those refits fall back to
  # glmnet's default full lambda path, interpolating at `lambda`.
  lambda_seq <- lambda * exp(seq(log(20), 0, length.out = 20))
  coef_at_lambda <- function(xx, yy) {
    extract <- function(fit) {
      co <- as.numeric(coef(fit, s = lambda))
      if (length(co) != ncol(xx) + 1 || any(!is.finite(co))) {
        stop("unusable coefficient vector")
      }
      co[-1]  # drop intercept
    }
    result <- tryCatch(
      extract(suppressWarnings(
        glmnet::glmnet(xx, yy, family = "binomial", alpha = 1,
                       lambda = lambda_seq))),
      error = function(e) NULL)
    if (is.null(result)) {
      result <- extract(suppressWarnings(
        glmnet::glmnet(xx, yy, family = "binomial", alpha = 1)))
    }
    result
  }
  full_coef <- coef_at_lambda(x, y)
  names(full_coef) <- colnames(x)
  n <- nrow(x)
  boot_coef <- matrix(0, nrow = B, ncol = ncol(x),
                      dimnames = list(NULL, colnames(x)))
  set.seed(seed)
  for (b in seq_len(B)) {
    idx <- sample.int(n, n, replace = TRUE)
    boot_coef[b, ] <- coef_at_lambda(x[idx, , drop = FALSE], y[idx])
  }
  rows <- lapply(colnames(x), function(v) {
    co <- boot_coef[, v]
    included <- co != 0
    full <- full_coef[[v]]
    sign_stability <- if (sum(included) == 0) {
      NA_real_
    } else if (full != 0) {
      mean(sign(co[included]) == sign(full))
    } else {
      max(mean(co[included] > 0), mean(co[included] < 0))
    }
    data.frame(
      feature = v,
      group = feature_group(v),
      full_sample_coefficient = full,
      inclusion_frequency = mean(included),
      sign_stability = sign_stability,
      mean_coefficient = mean(co),
      median_coefficient = median(co),
      sd_coefficient = sd(co),
      ci_lower = unname(quantile(co, 0.025)),
      ci_upper = unname(quantile(co, 0.975)),
      row.names = NULL
    )
  })
  tab <- do.call(rbind, rows)
  tab <- tab[order(-tab$inclusion_frequency,
                   -abs(tab$full_sample_coefficient)), ]
  rownames(tab) <- NULL
  attr(tab, "B") <- B
  attr(tab, "lambda") <- lambda
  tab
}
