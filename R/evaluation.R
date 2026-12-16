#' Ranking evaluation: AUC, DeLong test, lift and targeting economics

#' ROC AUC with DeLong confidence interval.
auc_with_ci <- function(y, score) {
  roc_obj <- pROC::roc(y, score, quiet = TRUE)
  ci <- pROC::ci.auc(roc_obj, method = "delong")
  list(auc = as.numeric(pROC::auc(roc_obj)),
       ci_lower = as.numeric(ci[1]), ci_upper = as.numeric(ci[3]),
       roc = roc_obj)
}

#' Paired DeLong test comparing two models' scores on the same customers.
paired_delong <- function(y, score_a, score_b) {
  roc_a <- pROC::roc(y, score_a, quiet = TRUE)
  roc_b <- pROC::roc(y, score_b, quiet = TRUE)
  test <- pROC::roc.test(roc_a, roc_b, method = "delong", paired = TRUE)
  list(statistic = unname(test$statistic), p_value = test$p.value)
}

#' Targeting performance when contacting the top-k ranked customers.
#'
#' @param y Binary evaluation target.
#' @param score Model scores (higher = more likely to buy).
#' @param k Contact budget (800 in the original design).
top_k_performance <- function(y, score, k = 800) {
  stopifnot(k <= length(y))
  ranked <- order(score, decreasing = TRUE)
  captured <- sum(y[ranked[seq_len(k)]])
  positives <- sum(y)
  base_rate <- mean(y)
  list(
    k = k,
    positives_total = positives,
    positives_captured = captured,
    precision_at_k = captured / k,
    recall_at_k = captured / positives,
    base_rate = base_rate,
    lift_at_k = (captured / k) / base_rate,
    random_benchmark_captured = k * base_rate
  )
}

#' Decile lift table (decile 1 = highest scores).
decile_lift <- function(y, score) {
  ranked <- order(score, decreasing = TRUE)
  y_ranked <- y[ranked]
  n <- length(y)
  decile <- ceiling(seq_len(n) / n * 10)
  rows <- lapply(seq_len(10), function(d) {
    idx <- decile == d
    data.frame(
      decile = d,
      customers = sum(idx),
      positives = sum(y_ranked[idx]),
      response_rate = mean(y_ranked[idx]),
      lift = mean(y_ranked[idx]) / mean(y),
      cumulative_positives = sum(y_ranked[decile <= d]),
      cumulative_recall = sum(y_ranked[decile <= d]) / sum(y)
    )
  })
  do.call(rbind, rows)
}

#' Brier score, log-loss and calibration-in-the-large.
calibration_summary <- function(y, prob) {
  clipped <- pmin(pmax(prob, 1e-15), 1 - 1e-15)
  list(brier = mean((y - prob)^2),
       log_loss = -mean(y * log(clipped) +
                          (1 - y) * log(1 - clipped)),
       mean_predicted = mean(prob),
       observed_rate = mean(y))
}

#' Illustrative targeting economics under a fixed contact budget.
#'
#' Compares model-ranked targeting with random selection of the same number
#' of customers. Cost and margin are explicit assumptions, not estimates
#' from the benchmark data.
#'
#' @param perf Output of [top_k_performance()].
#' @param contact_cost Assumed cost per contacted customer.
#' @param margin_per_policy Assumed contribution margin per policy sold.
targeting_economics <- function(perf, contact_cost = 5,
                                margin_per_policy = 100) {
  model_profit <- perf$positives_captured * margin_per_policy -
    perf$k * contact_cost
  random_profit <- perf$random_benchmark_captured * margin_per_policy -
    perf$k * contact_cost
  list(
    assumed_contact_cost = contact_cost,
    assumed_margin_per_policy = margin_per_policy,
    model_expected_profit = model_profit,
    random_expected_profit = random_profit,
    incremental_profit_vs_random = model_profit - random_profit,
    breakeven_precision = contact_cost / margin_per_policy
  )
}
