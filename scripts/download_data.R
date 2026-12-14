#!/usr/bin/env Rscript
#' Download the public TICDATA2000 files into data/raw/.
#' Usage (from the repository root): Rscript scripts/download_data.R

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
root <- if (length(file_arg) > 0) {
  normalizePath(file.path(dirname(sub("^--file=", "", file_arg[1])), ".."))
} else {
  getwd()
}
source(file.path(root, "R", "data.R"))
download_tic_data(file.path(root, "data", "raw"))
cat("TICDATA2000 files are in data/raw/\n")
