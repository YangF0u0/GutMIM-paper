get_script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) > 0) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = TRUE)))
  }
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    path <- rstudioapi::getActiveDocumentContext()$path
    if (nzchar(path)) return(dirname(normalizePath(path, winslash = "/", mustWork = TRUE)))
  }
  stop("Cannot determine the current R script directory.")
}
setwd(get_script_dir())
paper_output_dir <- Sys.getenv("GUTMIM_TASK_OUTPUT", unset = file.path(getwd(), "outputs"))


plot_results <- function(mode, seed) {
args <- c(mode, seed)
if (length(args) != 2) stop("Usage: Rscript plot.R MODE SEED")
directory <- file.path(paper_output_dir, args[1], paste0("seed_", args[2]))
read_result <- function(name) read.delim(file.path(directory, name), check.names = FALSE)
metrics <- read_result("metrics.tsv")
pdf(file.path(directory, "results.pdf"), width = 7, height = 5)
plot.new()
text(0.05, seq(0.9, 0.1, length.out = nrow(metrics)),
     paste(metrics$metric, format(signif(metrics$value, 4))), adj = 0)
if (file.exists(file.path(directory, "predictions.tsv"))) {
  frame <- read_result("predictions.tsv")
  if (all(c("observed", "predicted") %in% names(frame))) {
    plot(frame$observed, frame$predicted, xlab = "Observed", ylab = "Predicted",
         pch = 16, col = "#3D8C9580")
    abline(0, 1, lty = 2)
  } else if ("predicted_age" %in% names(frame) && args[1] == "development") {
    plot(frame$age_months, frame$predicted_age, xlab = "Observed age (months)",
         ylab = "Predicted age (months)", pch = 16, col = "#3D8C9580")
    abline(0, 1, lty = 2)
  } else if ("predicted_stage" %in% names(frame)) {
    counts <- table(frame$stage, frame$predicted_stage)
    barplot(counts, beside = TRUE, legend.text = TRUE, xlab = "Predicted state", ylab = "Samples")
  } else if ("score" %in% names(frame)) {
    boxplot(score ~ observed, data = frame, xlab = "Observed class", ylab = "Disease probability")
  }
}
if (file.exists(file.path(directory, "projection.tsv"))) {
  frame <- read_result("projection.tsv")
  plot(frame$PC1, frame$PC2, xlab = "PC1", ylab = "PC2", pch = 16, col = "#3D8C9580")
}
if (file.exists(file.path(directory, "masked_reconstruction.tsv"))) {
  frame <- read_result("masked_reconstruction.tsv")
  plot(frame$observed_clr, frame$predicted_clr, xlab = "Observed CLR", ylab = "Masked reconstruction CLR", pch = 16, col = "#3D8C9580")
  abline(0, 1, lty = 2)
}
if (file.exists(file.path(directory, "robustness.tsv"))) {
  frame <- read_result("robustness.tsv")
  plot(frame$cosine_similarity, frame$embedding_distance, xlab = "Cosine similarity", ylab = "Embedding distance", pch = 16)
}
for (name in c("interactions.tsv", "network.tsv")) {
  if (!file.exists(file.path(directory, name))) next
  frame <- read_result(name)
  matrix <- as.matrix(xtabs(response ~ source + target, data = aggregate(response ~ source + target, frame, mean)))
  if (all(dim(matrix) > 1)) heatmap(matrix, Rowv = NA, Colv = NA, scale = "none", col = colorRampPalette(c("#355F9A", "white", "#B44A47"))(31), margins = c(10, 10))
}
if (file.exists(file.path(directory, "associations.tsv"))) {
  frame <- read_result("associations.tsv")
  hist(frame$distance_correlation_squared_unbiased, xlab = "Unbiased squared distance correlation", main = "Taxon-metabolite associations")
}
if (file.exists(file.path(directory, "attention.tsv"))) {
  frame <- read_result("attention.tsv")
  values <- colMeans(frame[c("C_cooccurrence", "C_taxonomy", "C_abundance")])
  barplot(values, las = 2, ylab = "Mean attention contribution", col = c("#355F9A", "#3D8C95", "#B47845"))
}
dev.off()

}
