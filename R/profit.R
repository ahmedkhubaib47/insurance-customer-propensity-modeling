#' Targeting economics: profit curves and cost/margin sensitivity
#'
#' A fixed top-800 rule is arbitrary. Under explicit economics the decision
#' is marginal: contact customers in descending probability order while the
#' expected contribution p * margin exceeds the contact cost, i.e. while
#' p > contact_cost / margin. Two profit curves are reported:
#' \itemize{
#'   \item ex-ante expected profit, sum(p_i * margin - cost) over targeted
#'     customers, which is the curve available when the decision is made;
#'   \item ex-post realised profit on the evaluation set, using actual
#'     buyers captured, which shows what the rule would have earned.
#' }
#' Cost and margin are stated assumptions, not estimates from the benchmark
#' data, so results are presented across a sensitivity grid rather than as
#' a single point claim.

#' Profit as a function of targeting depth (customers contacted in
#' descending predicted-probability order).
#'
#' @param y Binary outcomes (evaluation set).
#' @param prob Predicted probabilities aligned with `y`.
#' @param contact_cost Assumed cost per contacted customer.
#' @param margin Assumed contribution margin per policy sold.
#' @return Data frame with one row per depth: buyers captured, precision,
#'   expected (ex-ante) profit and realised (ex-post) profit.
profit_curve <- function(y, prob, contact_cost, margin) {
  ord <- order(prob, decreasing = TRUE)
  y_ranked <- y[ord]
  p_ranked <- prob[ord]
  depth <- seq_along(y)
  captured <- cumsum(y_ranked)
  data.frame(
    depth = depth,
    prob_threshold = p_ranked,
    buyers_captured = captured,
    precision = captured / depth,
    expected_profit = cumsum(p_ranked * margin - contact_cost),
    realised_profit = captured * margin - depth * contact_cost
  )
}

#' Profit-maximising targeting depth from a profit curve.
#'
#' @param curve Output of [profit_curve()].
#' @param basis "expected" (ex-ante, the decision rule) or "realised"
#'   (ex-post optimum, shown only to gauge decision regret).
optimal_depth <- function(curve, basis = c("expected", "realised")) {
  basis <- match.arg(basis)
  profit <- if (basis == "expected") curve$expected_profit
            else curve$realised_profit
  # Depth 0 (contact nobody, profit 0) is always an option.
  best <- which.max(c(0, profit)) - 1L
  list(
    depth = best,
    expected_profit = if (best == 0) 0 else curve$expected_profit[best],
    realised_profit = if (best == 0) 0 else curve$realised_profit[best],
    buyers_captured = if (best == 0) 0 else curve$buyers_captured[best],
    precision = if (best == 0) NA_real_ else curve$precision[best]
  )
}

#' Sensitivity grid over contact cost and policy margin.
#'
#' For each scenario: break-even probability, ex-ante profit-maximising
#' depth, expected and realised profit at that depth, and the same
#' quantities under the fixed top-800 rule for comparison.
profit_scenarios <- function(y, prob, contact_costs, margins,
                             reference_depth = 800) {
  grid <- expand.grid(contact_cost = contact_costs, margin = margins)
  rows <- lapply(seq_len(nrow(grid)), function(i) {
    cost <- grid$contact_cost[i]
    margin <- grid$margin[i]
    curve <- profit_curve(y, prob, cost, margin)
    opt <- optimal_depth(curve, basis = "expected")
    opt_realised <- optimal_depth(curve, basis = "realised")
    ref <- curve[reference_depth, ]
    data.frame(
      contact_cost = cost,
      margin = margin,
      breakeven_probability = cost / margin,
      optimal_depth_expected = opt$depth,
      expected_profit_at_optimum = opt$expected_profit,
      realised_profit_at_optimum = opt$realised_profit,
      buyers_captured_at_optimum = opt$buyers_captured,
      optimal_depth_realised = opt_realised$depth,
      realised_profit_max = opt_realised$realised_profit,
      reference_depth = reference_depth,
      expected_profit_at_reference = ref$expected_profit,
      realised_profit_at_reference = ref$realised_profit,
      buyers_captured_at_reference = ref$buyers_captured
    )
  })
  do.call(rbind, rows)
}
