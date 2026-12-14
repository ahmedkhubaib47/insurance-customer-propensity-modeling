#' TICDATA2000 data access
#'
#' The Insurance Company Benchmark (COIL 2000) data are public and hosted by
#' the UCI Machine Learning Repository. Files are downloaded on demand into
#' `data/raw/` (git-ignored) rather than redistributed in this repository:
#' \itemize{
#'   \item `ticdata2000.txt` — 5,822 training rows, 85 predictors + target.
#'   \item `ticeval2000.txt` — 4,000 evaluation rows, 85 predictors.
#'   \item `tictgts2000.txt` — 4,000 evaluation targets (238 positives).
#' }
#' Predictors V1–V43 are sociodemographic variables and V44–V85 are
#' product-ownership variables, coded as in the original benchmark.

.tic_base_url <- paste0(
  "https://archive.ics.uci.edu/ml/machine-learning-databases/tic-mld/")

#' Download the three TICDATA2000 files if they are not already present.
#'
#' @param dir Directory to store raw files.
#' @return Invisibly, the directory path.
download_tic_data <- function(dir = file.path("data", "raw")) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  files <- c("ticdata2000.txt", "ticeval2000.txt", "tictgts2000.txt")
  for (f in files) {
    dest <- file.path(dir, f)
    if (file.exists(dest) && file.info(dest)$size > 0) next
    url <- paste0(.tic_base_url, f)
    status <- tryCatch(
      download.file(url, dest, mode = "wb", quiet = TRUE),
      error = function(e) 1L)
    if (!identical(status, 0L) || !file.exists(dest) ||
        file.info(dest)$size == 0) {
      # Fall back to curl, which handles some proxy configurations better.
      status <- system2("curl", c("-sL", "--max-time", "120",
                                  "-o", shQuote(dest), shQuote(url)))
    }
    if (!file.exists(dest) || file.info(dest)$size == 0) {
      stop("Failed to download ", url,
           ". Check network access or place the file manually in ", dir)
    }
  }
  invisible(dir)
}

#' Load and validate the TICDATA2000 training and evaluation sets.
#'
#' @param dir Directory containing the raw files (see [download_tic_data()]).
#' @return A list with `x_train`, `y_train`, `x_eval`, `y_eval` and
#'   `feature_names`.
load_tic_data <- function(dir = file.path("data", "raw")) {
  download_tic_data(dir)
  train <- read.table(file.path(dir, "ticdata2000.txt"))
  eval_x <- read.table(file.path(dir, "ticeval2000.txt"))
  eval_y <- scan(file.path(dir, "tictgts2000.txt"), quiet = TRUE)

  stopifnot(nrow(train) == 5822, ncol(train) == 86,
            nrow(eval_x) == 4000, ncol(eval_x) == 85,
            length(eval_y) == 4000)
  feature_names <- paste0("V", seq_len(85))
  x_train <- as.matrix(train[, 1:85])
  x_eval <- as.matrix(eval_x)
  colnames(x_train) <- feature_names
  colnames(x_eval) <- feature_names
  y_train <- as.integer(train[[86]])
  y_eval <- as.integer(eval_y)
  stopifnot(all(y_train %in% c(0L, 1L)), all(y_eval %in% c(0L, 1L)))

  list(x_train = x_train, y_train = y_train,
       x_eval = x_eval, y_eval = y_eval,
       feature_names = feature_names)
}

#' Predictor group (sociodemographic vs product ownership) for a variable.
feature_group <- function(feature) {
  idx <- as.integer(sub("^V", "", feature))
  ifelse(idx <= 43, "Sociodemographic", "Product ownership")
}
