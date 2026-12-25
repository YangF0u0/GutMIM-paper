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
paper_output_dir <- Sys.getenv("GUTMIM_TASK_OUTPUT", unset = file.path(getwd(), "outputs"))

dir.create(file.path(paper_output_dir, "figures"),recursive=TRUE,showWarnings=FALSE)
if (identical(Sys.getenv("GUTMIM_TASK_MODE"), "burden")) {
  status <- system2(file.path(R.home("bin"), "Rscript"), "_impl/plot_burden.R")
  if (status != 0) stop("Burden plotting failed")
  quit(save = "no")
}
source("_impl/plot_single.R")
for (stage in c("multilabel", "radar", "per_disease")) {
  status <- system2(file.path(R.home("bin"), "Rscript"), c("_impl/plot_multilabel.R", stage))
  if (status != 0) stop("Multilabel plotting failed: ", stage)
}

status <- system2(file.path(R.home("bin"), "Rscript"), "_impl/plot_burden.R")
if (status != 0) stop("Burden plotting failed")
