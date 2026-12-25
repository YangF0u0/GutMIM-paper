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
setwd(get_script_dir())

paper_root <- normalizePath("../../..", mustWork = TRUE)
output <- Sys.getenv("GUTMIM_TASK_OUTPUT", unset = file.path(paper_root, "outputs/disease_classification"))
result <- file.path(output, "burden/sample_metrics.tsv")
if (file.exists(result)) {
  samples <- read.delim(result, stringsAsFactors = FALSE, colClasses = c(sample_id = "character"))
  samples$K <- samples$burden
  samples$set_f1 <- samples$f1
} else {
  samples <- read.delim(file.path(paper_root, "figures/source_data/manuscript/fig03c_burden_sample_metrics.tsv"),
                        stringsAsFactors = FALSE, colClasses = c(sample_id = "character"))
}
registry <- read.delim(file.path(paper_root, "manifests/plot_methods.tsv"), stringsAsFactors = FALSE)
methods <- registry$method[registry$method %in% unique(samples$method)]
stopifnot(length(methods) > 0L, all(unique(samples$method) %in% methods))
colors <- setNames(registry$color, registry$method)
colors[c("GutMIM-FT", "GutMIM-Rand", "MGM", "MGM2", "Waypoint", "GUT-FORMer", "DeepMicro", "RF")] <-
  c("#B74749", "#5E7B95", "#5C95BB", "#91BBD4", "#64ABA4", "#CCB56E", "#78A97D", "#A18DB9")
colors["P/A-LR"] <- "#6B7280"
stopifnot(!anyNA(colors))

stopifnot(all(c("method", "sample_id", "seed", "K", "set_f1") %in% names(samples)))
samples <- samples[samples$method %in% methods & !is.na(samples$K) & samples$K > 0 &
                     is.finite(samples$set_f1), ]
stopifnot(all(nzchar(trimws(samples$sample_id))), !anyNA(samples$sample_id),
          all(samples$set_f1 >= 0 & samples$set_f1 <= 1),
          !anyDuplicated(samples[c("method", "sample_id", "seed", "K")]))
# Average the repeated seeds within a sample before estimating uncertainty across samples.
by_sample <- aggregate(set_f1 ~ method + sample_id + K, samples, mean)
summary <- aggregate(set_f1 ~ method + K, by_sample, function(values) {
  c(mean = mean(values), se = sd(values) / sqrt(length(values)), n = length(values))
})
summary <- do.call(data.frame, summary)
names(summary) <- c("method", "K", "mean", "se", "n")
summary$lower <- pmax(0, summary$mean - 1.96 * summary$se)
summary$upper <- pmin(1, summary$mean + 1.96 * summary$se)
ks <- sort(unique(summary$K))
stopifnot(length(ks) > 1L, setequal(summary$method, methods),
          all(table(summary$method, summary$K) == 1L))

# The coordinates use points in a fixed viewport shared with the supplementary
# legend and radar assembly. Live text and native SVG objects are exported.
x <- function(k) 44.98 + (192.72 - 44.98) * (k - min(ks)) / diff(range(ks))
y <- function(f1) 73.63 - (73.63 - 11.10) * f1
xy <- function(x, y) paste(sprintf("%.3f,%.3f", x, y), collapse = " ")
line <- function(x1, y1, x2, y2, ink, width) {
  sprintf('<line x1="%.3f" y1="%.3f" x2="%.3f" y2="%.3f" stroke="%s" stroke-width="%.3f"/>',
          x1, y1, x2, y2, ink, width)
}
label <- function(text, x, y, align = "middle", ink = "#303030") {
  sprintf('<text x="%.3f" y="%.3f" text-anchor="%s" font-size="6" fill="%s">%s</text>',
          x, y, align, ink, text)
}
guides <- seq(0, 1, .25)
rows <- c('<svg xmlns="http://www.w3.org/2000/svg" width="204.09pt" height="102.05pt" viewBox="0 0 204.09 102.05" font-family="Nimbus Sans, Helvetica, sans-serif">',
          '<rect width="204.09" height="102.05" fill="#FFFFFF"/>',
          line(37.60, y(guides), 200.11, y(guides), "#E3E6E8", .43))
series <- setNames(lapply(methods, function(method) {
  values <- summary[summary$method == method, ]
  values[order(values$K), ]
}), methods)
for (method in methods) {
  s <- series[[method]]
  if (!anyNA(s$se)) {
    rows <- c(rows, sprintf('<polygon points="%s" fill="%s" fill-opacity="0.08"/>',
                           xy(c(x(s$K), rev(x(s$K))), c(y(s$upper), rev(y(s$lower)))),
                           colors[[method]]))
  }
}
for (method in c(setdiff(methods, "GutMIM-FT"), intersect("GutMIM-FT", methods))) {
  s <- series[[method]]
  rows <- c(rows, sprintf('<polyline points="%s" stroke="%s" stroke-width="0.84" stroke-opacity="0.90" fill="none"/>',
                         xy(x(s$K), y(s$mean)), colors[[method]]),
            sprintf('<circle cx="%.3f" cy="%.3f" r="1.08" fill="%s"/>',
                    x(s$K), y(s$mean), colors[[method]]))
}
rows <- c(rows, line(37.60, 7.97, 37.60, 76.75, "#303030", .75),
          line(37.60, 76.75, 200.11, 76.75, "#303030", .75),
          line(34.86, y(guides), 37.60, y(guides), "#303030", .60),
          line(x(ks), 76.75, x(ks), 79.49, "#303030", .60),
          label(sprintf("%.2f", guides), 29.53, y(guides) + 2.07, "end", "#4D4D4D"),
          label(ks, x(ks), 88.95, ink = "#4D4D4D"),
          label("Number of disease labels per sample", 118.85, 98.81),
          '<text transform="translate(12.10 42.36) rotate(-90)" text-anchor="middle" font-size="6" fill="#303030">Sample-wise F1</text>',
          '</svg>')
dir.create(file.path(output, "figures"), recursive = TRUE, showWarnings = FALSE)
writeLines(rows, file.path(output, "figures/fig03c_comorbidity.svg"), useBytes = TRUE)
