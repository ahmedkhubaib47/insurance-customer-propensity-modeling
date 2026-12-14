#' Propensity models: logistic regression and LASSO
#'
#' Both models treat the 85 benchmark predictors as numeric codes, as in
#' the original analysis. The logistic baseline is fitted on standardised
#' predictors so coefficients are comparable (odds ratio per 1 SD); the
#' LASSO uses glmnet's internal standardisation with the penalty chosen by
#' 10-fold cross-validation maximising AUC, matching the ranking objective
#' of the targeting problem.

#' Standardise predictors using training means and standard deviations.
standardise <- function(x_train, x_eval) {
  centre <- colMeans(x_train)
  scale_ <- apply(x_train, 2, sd)
  scale_[scale_ == 0] <- 1
  list(
    train = sweep(sweep(x_train, 2, centre, "-"), 2, scale_, "/"),
    eval = sweep(sweep(x_eval, 2, centre, "-"), 2, scale_, "/"),
    centre = centre, scale = scale_
  )
}

#' Fit the full logistic regression baseline.
fit_logistic <- function(x_train_std, y_train) {
  df <- data.frame(y = y_train, x_train_std, check.names = FALSE)
  suppressWarnings(glm(y ~ ., data = df, family = binomial()))
}

#' Predict probabilities from the logistic baseline.
predict_logistic <- function(model, x_std) {
  df <- as.data.frame(x_std, check.names = FALSE)
  as.numeric(predict(model, newdata = df, type = "response"))
}

#' Fit LASSO logistic regression with cross-validated penalty.
#'
#' @param x_train Raw training predictor matrix.
#' @param y_train Binary training target.
#' @param seed Seed for fold assignment.
#' @return The cv.glmnet object.
fit_lasso <- function(x_train, y_train, seed = 20261214) {
  set.seed(seed)
  glmnet::cv.glmnet(x_train, y_train, family = "binomial", alpha = 1,
                    type.measure = "auc", nfolds = 10)
}

#' Predict probabilities from the LASSO at a chosen lambda rule.
predict_lasso <- function(model, x, s = "lambda.min") {
  as.numeric(predict(model, newx = x, s = s, type = "response"))
}

#' Non-zero LASSO coefficients at a chosen lambda rule, sorted by size.
lasso_coefficients <- function(model, s = "lambda.min") {
  co <- as.matrix(coef(model, s = s))
  tab <- data.frame(feature = rownames(co), coefficient = co[, 1],
                    row.names = NULL)
  tab <- tab[tab$feature != "(Intercept)" & tab$coefficient != 0, ]
  tab$group <- feature_group(tab$feature)
  tab[order(-abs(tab$coefficient)), ]
}

#' Logistic coefficient table with odds ratios per 1 SD.
logistic_coefficients <- function(model) {
  s <- coef(summary(model))
  tab <- data.frame(
    feature = rownames(s),
    estimate = s[, "Estimate"],
    std_error = s[, "Std. Error"],
    z_value = s[, "z value"],
    p_value = s[, "Pr(>|z|)"],
    odds_ratio_per_sd = exp(s[, "Estimate"]),
    row.names = NULL
  )
  tab <- tab[tab$feature != "(Intercept)", ]
  tab$group <- feature_group(tab$feature)
  tab[order(-abs(tab$estimate)), ]
}
