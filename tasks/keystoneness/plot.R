get_script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) > 0) return(dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash="/", mustWork=TRUE)))
  if (requireNamespace("rstudioapi", quietly=TRUE) && rstudioapi::isAvailable()) {
    path <- rstudioapi::getActiveDocumentContext()$path
    if (nzchar(path)) return(dirname(normalizePath(path,winslash="/",mustWork=TRUE)))
  }
  stop("Cannot determine the current R script directory.")
}
script_dir <- get_script_dir()
if (basename(script_dir) == "_impl") script_dir <- dirname(script_dir)
setwd(script_dir)

dir.create("outputs/figures/discovery",recursive=TRUE,showWarnings=FALSE)
dir.create("outputs/figures/branches",recursive=TRUE,showWarnings=FALSE)
source("_impl/plot_discovery.R")
source("_impl/plot_branches.R")
