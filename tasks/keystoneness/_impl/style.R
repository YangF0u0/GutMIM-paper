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
# Shared styling and vector devices for the T2D result panels.
library(grid)

phenotypes <- c("normal_glycemia", "IFG", "IGT", "IFG+IGT", "untreated_T2D")
phenotype_labels <- c("Normal", "IFG", "IGT", "IFG+IGT", "T2D")
phenotype_colors <- setNames(c("#3C79A5", "#5B956A", "#D5A33B", "#9A6FB0", "#C24E46"), phenotypes)
ink <- "#202B35"

mm <- function(x) unit(x, "mm")
native <- function(x) unit(x, "native")
figure_text <- function(label, x, y, size = 6, face = "plain", just = "centre", rot = 0,
                        col = ink) {
  if (is.language(label)) label <- as.expression(label)
  grid.text(label, x, y, just = just, rot = rot,
            gp = gpar(fontsize = size, fontface = face, col = col))
}

at_mm <- function(x, y, w, h, xscale = c(0, 1), yscale = c(0, 1)) {
  pushViewport(viewport(x = mm(x), y = unit(1, "npc") - mm(y), width = mm(w), height = mm(h),
                        just = c("left", "top"), xscale = xscale, yscale = yscale, clip = "off"))
}

panel_tag <- function(tag, x, y) {
  figure_text(tag, mm(x), unit(1, "npc") - mm(y), size = 8, face = "bold", just = "left", col = "black")
}

panel_axes <- function(xt, yt, xl = as.character(xt), yl = as.character(yt),
                       xlab = NULL, ylab = NULL, y_offset = 8) {
  gp <- gpar(col = ink, lwd = 0.8, lineend = "butt")
  zero <- unit(0, "npc")
  one <- unit(1, "npc")
  grid.lines(unit.c(zero, zero, one), unit.c(one, zero, zero), gp = gp)
  grid.segments(native(xt), zero, native(xt), mm(-1), gp = gp)
  grid.segments(zero, native(yt), mm(-1), native(yt), gp = gp)
  figure_text(xl, native(xt), mm(-2.8))
  figure_text(yl, mm(-1.8), native(yt), just = "right")
  if (!is.null(xlab)) figure_text(xlab, unit(.5, "npc"), mm(-6.1), 6.5, "bold")
  if (!is.null(ylab)) figure_text(ylab, mm(-y_offset), unit(.5, "npc"), 6.5, "bold", rot = 90)
}

read_result <- function(root, file) {
  read.delim(file.path(root, file), check.names = FALSE, na.strings = c("", "NA", "NaN"))
}

plot_range <- function(values, lower = .025, upper = .24, zero = FALSE) {
  limits <- range(values)
  span <- diff(limits)
  if (span <= 0) stop("Cannot plot a constant range")
  c(if (zero) min(0, limits[1]) else limits[1] - lower * span, limits[2] + upper * span)
}

visible_ticks <- function(limits, n = 4) {
  ticks <- pretty(limits, n = n)
  ticks[ticks >= limits[1] & ticks <= limits[2]]
}

log_ticks <- function(limits) {
  ticks <- seq(ceiling(limits[1]), floor(limits[2]))
  ticks[ticks >= limits[1] & ticks <= limits[2]]
}

p_text <- function(p) {
  if (p == 0) return(quote(italic(p) < 2.2 %*% 10^-16))
  if (p >= .001) return(bquote(italic(p) == .(sprintf("%.4f", p))))
  parts <- strsplit(sprintf("%.1e", p), "e", fixed = TRUE)[[1]]
  bquote(italic(p) == .(parts[1]) %*% 10^.(as.integer(parts[2])))
}

panel_stats <- function(label, p) {
  top <- unit(1, "npc")
  figure_text(label, mm(1.6), top - mm(2.7), 6.5, just = "left")
  figure_text(as.expression(p_text(p)), mm(1.6), top - mm(5.8), 6.5, just = "left")
}

spearman_label <- function(rho) bquote("Spearman's" ~ rho == .(sprintf("%.3f", rho)))

scatter_points <- function(x, y, col) {
  grid.points(native(x), native(y), pch = 16, size = mm(.81),
              gp = gpar(col = adjustcolor(col, alpha.f = .60)))
}

linear_fit <- function(x, y, limits) {
  fit <- lm(y ~ x)
  grid.lines(native(limits), native(predict(fit, data.frame(x = limits))),
             gp = gpar(col = ink, lwd = 1.25))
}

figure_legend <- function(labels, colors, x, y, marker = "point") {
  widths <- convertWidth(stringWidth(labels), "mm", valueOnly = TRUE) + 4
  gap <- 2.4
  left <- x - (sum(widths) + gap * (length(labels) - 1)) / 2
  y <- unit(1, "npc") - mm(y)
  for (i in seq_along(labels)) {
    if (marker == "line") {
      grid.segments(mm(left), y, mm(left + 2.9), y, gp = gpar(col = colors[i], lwd = 1.4))
    } else if (marker == "square") {
      grid.rect(mm(left + 1.3), y, mm(2.5), mm(1.6), gp = gpar(col = NA, fill = colors[i]))
    } else {
      grid.points(mm(left + 1.2), y, pch = 16, size = mm(1.55), gp = gpar(col = colors[i]))
    }
    figure_text(labels[i], mm(left + 3.7), y, just = "left")
    left <- left + widths[i] + gap
  }
}

# Cairo adds a creation date automatically. Blanking this optional field preserves xref offsets.
strip_pdf_creation_date <- function(path) {
  bytes <- readBin(path, "raw", n = file.info(path)$size)
  offsets <- grepRaw("/CreationDate (", bytes, fixed = TRUE, all = TRUE)
  for (start in offsets) {
    end <- start + match(as.raw(41), bytes[start:length(bytes)]) - 1L
    bytes[seq.int(start, end)] <- as.raw(32)
  }
  if (length(offsets)) writeBin(bytes, path)
}

save_figure <- function(stem, width, height, draw, formats = c("pdf", "png")) {
  debug <- Sys.getenv("CAIRO_DEBUG_PDF", unset = NA_character_)
  on.exit(if (is.na(debug)) Sys.unsetenv("CAIRO_DEBUG_PDF") else Sys.setenv(CAIRO_DEBUG_PDF = debug))
  # Keep the optional PDF information dictionary outside compressed object streams.
  Sys.setenv(CAIRO_DEBUG_PDF = "1")
  for (format in formats) {
    output <- paste0(stem, ".", format)
    temporary <- tempfile(pattern = paste0(".", basename(stem), "-"), tmpdir = dirname(stem))
    if (format == "pdf") {
      cairo_pdf(temporary, width = width / 25.4, height = height / 25.4,
                family = "Arial", pointsize = 6, bg = "white")
    } else {
      png(temporary, width = width, height = height, units = "mm", res = 450,
          pointsize = 6, type = "cairo", family = "Arial", bg = "white")
    }
    tryCatch({
      grid.newpage()
      pushViewport(viewport(gp = gpar(fontfamily = "Arial", fontsize = 6)))
      draw()
      popViewport()
    }, finally = dev.off())
    if (format == "pdf") strip_pdf_creation_date(temporary)
    if (!file.rename(temporary, output)) stop("Could not replace ", output)
  }
}
