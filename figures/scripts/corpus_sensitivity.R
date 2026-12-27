get_script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) > 0) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[1]),
                                 winslash = "/", mustWork = TRUE)))
  }
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    path <- rstudioapi::getActiveDocumentContext()$path
    if (nzchar(path)) return(dirname(normalizePath(path, winslash = "/", mustWork = TRUE)))
  }
  stop("Cannot determine the current R script directory.")
}
launch_dir <- getwd()
setwd(get_script_dir())
source("paper_plot_style.R", chdir = FALSE)
start_paper_plot("figS03", launch_dir)
a <- read.delim("../source_data/figS03a_reconstruction_robustness.tsv", check.names = FALSE)
b <- read.delim("../source_data/figS03b_ecological_alignment.tsv", check.names = FALSE)
row_order <- c("Full", "80%", "50%", "HMC only", "PRIME only")
stopifnot(identical(a$label, row_order), identical(b$label, row_order))
display_labels <- c("Pooled HMC + PRIME (100%)", "Pooled HMC + PRIME (80%)", "Pooled HMC + PRIME (50%)", "HMC only", "PRIME only")
draw_matrix <- function(id, d, fields, headings, show_rows) {
  values <- as.matrix(d[, fields])
  stopifnot(all(is.finite(values)))
  ranks <- sapply(seq_along(fields), function(j) {
    rank(if (fields[j] == "mam_huber") values[, j] else -values[, j],
         ties.method = "average")
  })
  open_panel(id)
  par(mar = c(0.7, 0.5, 0.5, 0.5), family = "sans", xpd = FALSE)
  plot.new()
  n <- length(fields)
  left <- if (show_rows) -1.15 else 0.45
  plot.window(xlim = c(left, n + 0.52), ylim = c(0.35, 6.25))
  y <- c(4.8, 3.8, 2.8, 1.8, 0.8)
  radius_units <- function(mm) mm / 25.4 / par("pin")[1] * diff(par("usr")[1:2])
  if (show_rows) text(left + 0.1, 5.65, "Pretraining corpus", adj = 0, font = 2, cex = 0.96, col = "#253746")
  for (j in seq_len(n)) text(j, 5.65, headings[j], font = 2, cex = 0.96, col = "#253746")
  segments(left + 0.1, 5.35, n + 0.4, 5.35, col = "#D8E0E5", lwd = 1.1)
  for (i in seq_len(nrow(d))) {
    if (show_rows) text(left + 0.1, y[i], display_labels[i], adj = 0,
                        font = if (i == 1L) 2 else 1, cex = 1.05, col = "#253746")
    for (j in seq_len(n)) {
      r <- ranks[i, j]
      first <- r == min(ranks[, j])
      radius <- radius_units(4.4 * sqrt((0.04 + (5 - r) * 0.02) / 0.12))
      symbols(j, y[i], circles = radius, inches = FALSE, add = TRUE,
              bg = if (first) "#205B80" else "#D4E2EA", fg = NA)
      label <- if (fields[j] == "mtm_top5") sprintf("%.1f%%", 100 * values[i, j]) else sprintf("%.3f", values[i, j])
      text(j, y[i], label, cex = 0.88, col = if (first) "white" else "#243B4B",
           font = if (first) 2 else 1)
    }
  }

}

draw_matrix("figS03a", a, c("mtm_top5", "mam_huber", "combined_mrr"),
            c("MTM Top-5 ↑", "MAM Huber ↓", "Combined MRR ↑"), TRUE)
draw_matrix("figS03b", b, c("bray_curtis_rho", "shannon_rho"),
            c("Bray–Curtis ρ ↑", "Shannon ρ ↑"), FALSE)

finish_paper_plot()
