get_script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg)) return(dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = TRUE)))
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    path <- rstudioapi::getActiveDocumentContext()$path
    if (nzchar(path)) return(dirname(normalizePath(path, winslash = "/", mustWork = TRUE)))
  }
  stop("Cannot determine the current R script directory.")
}
script_dir <- get_script_dir()
if (basename(script_dir) == "_impl") script_dir <- dirname(script_dir)
setwd(script_dir)
paper_output_dir <- Sys.getenv("GUTMIM_TASK_OUTPUT", unset = file.path(getwd(), "outputs"))
source("_impl/style.R")
source("_impl/components.R")
root <- "../../figures/source_data/keystoneness"
output_root <- file.path(paper_output_dir, "figures")
data <- read_direction_data(root)
save_figure(file.path(output_root, "branches/genus_direction_aligned_decomposition"), 88, 72, function() {
  panel_tag("b", 3, 4)
  draw_branches(data, 33, 9, 51, 52, labels = TRUE)
})
