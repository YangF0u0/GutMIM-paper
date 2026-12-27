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
start_paper_plot("figS02", launch_dir)

ablation_data <- read.csv("../source_data/figS02a_model_selection_summary.csv", check.names = FALSE)
row_order <- c("Full", "w/o Taxonomy", "w/o Co-occurrence", "w/o Abundance", "MLP backbone")
stopifnot(nrow(ablation_data) == 5L, setequal(ablation_data$ablation, row_order))
ablation_data <- ablation_data[match(row_order, ablation_data$ablation), ]
display_labels <- c("All inputs + Performer", "w/o Taxonomy", "w/o Co-occurrence", "w/o Abundance", "All inputs + MLP")
headings <- c("MTM Top-5 ↑", "MAM Huber ↓", "Combined MRR ↑", "Mean rank ↓")
rank_columns <- c("mtm_top5_rank", "mvm_huber_rank", "combined_mrr_rank", "overall_rank")
ablation_data$mtm_top5_rank <- rank(-ablation_data$mtm_top5_mean, ties.method="average")
ablation_data$mvm_huber_rank <- rank(ablation_data$mvm_huber_mean, ties.method="average")
ablation_data$combined_mrr_rank <- rank(-ablation_data$combined_mrr_mean, ties.method="average")
ablation_data$overall_rank <- rank(ablation_data$mean_rank, ties.method="average")
stopifnot(all(abs(ablation_data$mean_rank - rowMeans(ablation_data[, rank_columns[1:3]])) < 1e-10))
stopifnot(all(c("mtm_top5_mean", "mvm_huber_mean", "combined_mrr_mean",
                "mean_rank", rank_columns) %in% names(ablation_data)))
values <- cbind(ablation_data$mtm_top5_mean, ablation_data$mvm_huber_mean,
                ablation_data$combined_mrr_mean, ablation_data$mean_rank)
rank_values <- as.matrix(ablation_data[, rank_columns])
stopifnot(all(is.finite(values)), all(is.finite(rank_values)))

open_panel("figS02a")
par(mar = c(0.5, 0.5, 0.5, 0.5), family = "sans", xpd = NA)
x <- c(1.0, 2.25, 3.5, 5.05)
y <- c(4.7, 3.7, 2.7, 1.7, 0.7)
plot.new()
plot.window(xlim = c(-1.4, 5.9), ylim = c(0.35, 6.15))

text(-1.25, 5.62, "Model configuration", adj = 0, font = 2, cex = 1.06, col = "#253746")
for (i in seq_along(x)) {
  text(x[i], 5.62, headings[i], font = 2, cex = 1.06, col = "#253746")
}
for (i in seq_along(y)) {
  text(-1.25, y[i], display_labels[i], adj = 0,
       font = if (i == 1L) 2 else 1, cex = 1.05, col = "#253746")
}
segments(-1.25, 5.39, 5.62, 5.39, col = "#D8E0E5", lwd = 1.1)
segments(4.25, 0.65, 4.25, 5.32, col = "#D8E0E5", lwd = 1.1)
for (i in seq_len(5L)) {
  for (j in seq_len(4L)) {
    rank <- rank_values[i, j]
    radius <- sqrt(0.04 + (5 - rank) * 0.02) * 0.72
    first <- rank == min(rank_values[, j])
    symbols(x[j], y[i], circles = radius, inches = FALSE, add = TRUE,
            bg = if (first) "#205B80" else "#D4E2EA", fg = NA)
    label <- if (j == 1L) sprintf("%.1f%%", 100 * values[i, j]) else
      if (j == 4L) sprintf("%.2f", values[i, j]) else
        sprintf("%.3f", values[i, j])
    text(x[j], y[i], label, cex = 0.88,
         col = if (first) "white" else "#243B4B",
         font = if (first) 2 else 1)
  }
}



d <- read.csv("../source_data/figS02b_head_layer_joint_loss.csv")
d <- d[order(d$heads,d$layers,d$step),]
configs <- unique(d$configuration)
first <- d[match(configs,d$configuration),]
cols <- setNames(grDevices::hcl.colors(length(unique(d$heads)),"Dark 3"),unique(d$heads))
lineset <- setNames(seq_along(unique(d$layers)),unique(d$layers))
d$configuration <- factor(d$configuration,levels=configs)

open_panel("figS02b")
par(mar=c(3.3,4.3,1.4,1),bty="l",las=1)
plot(range(d$step),range(d$joint_loss),type="n",xlab="Optimizer step",ylab="Validation joint loss",cex.axis=6/7)
ink<-unname(cols[as.character(first$heads)])
lty<-unname(lineset[as.character(first$layers)])
for(i in seq_along(configs)){
 series<-d[d$configuration==configs[i],]
 lines(series$step,series$joint_loss,col=ink[i],lty=lty[i],lwd=if(first$is_baseline[i]) 1.65 else 1)
}
legend("topright",legend=configs,col=ink,lty=lty,lwd=1.3,bty="n",cex=6/7,
       y.intersp=.95,seg.len=2,x.intersp=.5)


finish_paper_plot()
