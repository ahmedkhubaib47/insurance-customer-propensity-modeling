#' Threshold analysis: precision/recall/F1 trade-offs and cost-weighted
#' threshold choice
#'
#' The ranking view (top-k) and the classification view (probability
#' threshold) answer different operational questions. A threshold rule
#' contacts everyone above a cut-off, so its volume adapts to the score
#' distribution. Under asymmetric error costs the optimal cut-off is far
#' below 0.5: with a false positive costing one wasted contact and a false
#' negative costing a forgone policy margin, the decision-theoretic
#' threshold for calibrated probabilities is
#' c_fp / (c_fp + c_fn), which equals contact_cost / margin in the profit
#' formulation.

#' Confusion-matrix metrics across probability thresholds.
#'
#' Customers with prob >= threshold are targeted (predicted positive).
#'
#' @param y Binary outcomes.
#' @param prob Predicted probabilities.
#' @param thresholds Threshold grid.
#' @param cost_fp Cost of a false positive (wasted contact).
#' @param cost_fn Cost of a false negative (forgone net margin).
#' @return Data frame, one row per threshold.
threshold_metrics <- function(y, prob, thresholds,
                              cost_fp = 5, cost_fn = 95) {
  positives <- sum(y)
  rows <- lapply(thresholds, function(t) {
    targeted <- prob >= t
    tp <- sum(targeted & y == 1)
    fp <- sum(targeted & y == 0)
    fn <- positives - tp
    tn <- sum(!targeted & y == 0)
    precision <- if (tp + fp > 0) tp / (tp + fp) else NA_real_
    recall <- tp / positives
    f1 <- if (!is.na(precision) && precision + recall > 0) {
      2 * precision * recall / (precision + recall)
    } else {
      NA_real_
    }
    data.frame(
      threshold = t,
      n_targeted = tp + fp,
      tp = tp, fp = fp, fn = fn, tn = tn,
      precision = precision,
      recall = recall,
      f1 = f1,
      specificity = tn / (tn + fp),
      expected_cost = fp * cost_fp + fn * cost_fn
    )
  })
  do.call(rbind, rows)
}

#' Cost-optimal threshold on a fine grid, with the decision-theoretic
#' benchmark c_fp / (c_fp + c_fn) for comparison.
#'
#' The empirical optimum is computed on the supplied (evaluation) outcomes
#' and is therefore descriptive; the theoretical threshold is the rule that
#' would be applied prospectively to calibrated probabilities.
choose_cost_threshold <- function(y, prob, cost_fp = 5, cost_fn = 95) {
  grid <- sort(unique(c(seq(0.005, 0.60, by = 0.005),
                        quantile(prob, seq(0.50, 0.999, by = 0.001)))))
  tab <- threshold_metrics(y, prob, grid, cost_fp, cost_fn)
  best <- tab[which.min(tab$expected_cost), ]
  theoretical <- cost_fp / (cost_fp + cost_fn)
  at_theoretical <- threshold_metrics(y, prob, theoretical,
                                      cost_fp, cost_fn)
  list(
    cost_fp = cost_fp,
    cost_fn = cost_fn,
    theoretical_threshold = theoretical,
    empirical_optimal = best,
    at_theoretical_threshold = at_theoretical,
    grid = tab
  )
}
