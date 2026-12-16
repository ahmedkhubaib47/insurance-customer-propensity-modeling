#' GAM-style spline logistic regression
#'
#' The plain logistic baseline forces every predictor's log-odds effect to
#' be linear in its numeric code. Several TICDATA2000 predictors are
#' ordinal scales with many levels (e.g. income/age-type codes), where a
#' monotone-but-curved or non-monotone effect is plausible. This variant
#' keeps the LASSO-selected predictor set but expands the predictors with
#' enough distinct values (>= 8 in training) in natural cubic spline bases
#' (`splines::ns`), leaving low-cardinality ownership indicators linear.
#' It is a generalised additive model with unpenalised spline terms,
#' fitted by ordinary logistic regression.
#'
#' Knot placement needs care on these data: several ordinal predictors are
#' heavily concentrated at one code, so default quantile knots coincide
#' with the boundary and `ns()` fails. Interior knots are therefore placed
#' explicitly at distinct interior quantiles, supplemented from the
#' distinct observed values when quantiles collide, and the spline degrees
#' of freedom shrink accordingly for such variables.
#'
#' Variable selection uses the training set only (LASSO at lambda.min), so
#' evaluation-set comparisons remain honest; the selection step itself is
#' not re-run inside the spline fit, which is noted as a limitation.

#' Predictors with enough distinct training values to support a spline.
select_spline_variables <- function(x_train, candidate_vars,
                                    min_unique = 8) {
  unique_counts <- vapply(candidate_vars,
                          function(v) length(unique(x_train[, v])),
                          integer(1))
  candidate_vars[unique_counts >= min_unique]
}

#' Interior knots for a natural cubic spline on one predictor.
#'
#' Targets `df - 1` interior knots at equally spaced quantiles; when
#' quantiles collide (concentrated ordinal codes), distinct interior
#' observed values nearest the target quantiles are used instead. Returns
#' fewer knots if the predictor cannot support them.
spline_knots <- function(x, df = 3) {
  lo <- min(x)
  hi <- max(x)
  interior_values <- sort(unique(x[x > lo & x < hi]))
  if (length(interior_values) == 0 || df < 2) return(numeric(0))
  targets <- quantile(x, probs = seq_len(df - 1) / df, names = FALSE)
  knots <- unique(targets[targets > lo & targets < hi])
  if (length(knots) < df - 1) {
    # Supplement with distinct interior values closest to the targets.
    candidates <- setdiff(interior_values, knots)
    for (t in targets) {
      if (length(knots) >= df - 1 || length(candidates) == 0) break
      nearest <- candidates[which.min(abs(candidates - t))]
      knots <- sort(c(knots, nearest))
      candidates <- setdiff(candidates, nearest)
    }
  }
  sort(knots)
}

#' Fit the spline logistic model.
#'
#' @param x_train Raw training predictor matrix.
#' @param y_train Binary training target.
#' @param vars Predictor set (typically the LASSO-selected variables).
#' @param spline_vars Subset of `vars` expanded with natural cubic splines.
#' @param df Target degrees of freedom per spline basis (may shrink for
#'   concentrated predictors; see [spline_knots()]).
#' @return List with the glm fit, variable sets, knots used, per-variable
#'   spline degrees of freedom and total parameter count.
fit_spline_logistic <- function(x_train, y_train, vars, spline_vars,
                                df = 3) {
  stopifnot(all(spline_vars %in% vars))
  linear_vars <- setdiff(vars, spline_vars)
  knots <- lapply(spline_vars, function(v) spline_knots(x_train[, v], df))
  names(knots) <- spline_vars
  spline_terms <- vapply(spline_vars, function(v) {
    k <- knots[[v]]
    boundary <- range(x_train[, v])
    if (length(k) == 0) {
      v  # cannot support a spline; fall back to a linear term
    } else {
      sprintf("splines::ns(%s, knots = c(%s), Boundary.knots = c(%s, %s))",
              v, paste(format(k, scientific = FALSE), collapse = ", "),
              format(boundary[1], scientific = FALSE),
              format(boundary[2], scientific = FALSE))
    }
  }, character(1))
  formula <- as.formula(paste(
    "y ~", paste(c(spline_terms, linear_vars), collapse = " + ")))
  data <- data.frame(y = y_train, x_train[, vars, drop = FALSE],
                     check.names = FALSE)
  model <- suppressWarnings(glm(formula, data = data, family = binomial()))
  spline_df <- vapply(knots, function(k) length(k) + 1L, integer(1))
  list(model = model, vars = vars, spline_vars = spline_vars,
       linear_vars = linear_vars, df = df, knots = knots,
       spline_df_per_var = spline_df,
       n_parameters = length(coef(model)))
}

#' Predict probabilities from the spline logistic model.
#'
#' `splines::ns` bases carry their training knots, so prediction on new
#' data reuses the fitted basis (linear extrapolation beyond the boundary
#' knots) rather than re-deriving knots from the new data.
predict_spline_logistic <- function(fit, x) {
  data <- as.data.frame(x[, fit$vars, drop = FALSE], check.names = FALSE)
  as.numeric(predict(fit$model, newdata = data, type = "response"))
}
