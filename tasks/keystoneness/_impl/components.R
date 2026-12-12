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
read_direction_data <- function(result_root) {
  direction <- read.delim(file.path(result_root, "discovery", "genus_phenotype_direction.tsv"), check.names = FALSE)
  branch <- read.delim(file.path(result_root, "branches", "genus_direction_aligned_decomposition.tsv"), check.names = FALSE)
  classes <- c("IFG", "IGT", "IFG+IGT", "untreated_T2D")
  kinds <- c("cooccurrence", "abundance", "taxonomy")
  if (nrow(direction) != 80L || nrow(branch) != 60L ||
      anyDuplicated(direction[c("genus_key", "phenotype_class")]) ||
      anyDuplicated(branch[c("genus_key", "branch")])) stop("Expected unique 20 x 4 and 20 x 3 rows")
  keys <- unique(direction$genus_key[order(direction$display_rank)])
  if (length(keys) != 20L || !identical(as.integer(unique(direction$display_rank[order(direction$display_rank)])), 1:20))
    stop("Invalid direction order")
  if (!identical(keys, unique(branch$genus_key[order(branch$plot_rank)]))) stop("Direction and branch genus order differs")
  for (i in seq_along(keys)) {
    d <- direction[direction$genus_key == keys[i], ]
    b <- branch[branch$genus_key == keys[i], ]
    d <- d[match(classes, d$phenotype_class), ]
    b <- b[match(kinds, b$branch), ]
    if (anyNA(d$phenotype_class) || anyNA(b$branch) ||
        !identical(unique(d$display_name), unique(b$display_name)) ||
        any(!is.finite(d$rank_biserial)) || any(d$status != "evaluated") ||
        any(!is.finite(b$segment_value)) || any(!is.finite(b$S)) ||
        any(b$segment_value < 0) ||
        !isTRUE(all.equal(sum(b$segment_value), b$S[1], tolerance = 1e-10)) ||
        !isTRUE(all.equal(b$segment_start, c(0, head(b$segment_end, 2)), tolerance = 1e-10)) ||
        !isTRUE(all.equal(b$segment_end, cumsum(b$segment_value), tolerance = 1e-10)) ||
        !isTRUE(all.equal(d$S, rep(b$S[1], 4), tolerance = 1e-10)))
      stop("Direction or branch mismatch for ", keys[i])
  }
  list(direction = direction, branch = branch, keys = keys,
       names = direction$display_name[match(keys, direction$genus_key)],
       classes = classes, kinds = kinds,
       limit = max(abs(direction$rank_biserial)),
       score_max = max(branch$S))
}

format_direction_value <- function(value) {
  if (value == 0) return("0.00")
  digits <- if (round(value, 2) == 0) max(3L, min(8L, ceiling(-log10(abs(value))) + 1L)) else 2L
  if (digits == 8L && round(value, digits) == 0) return(sprintf("%.2e", value))
  sprintf(paste0("%.", digits, "f"), value)
}

branch_colors <- c(taxonomy = "#3B6FB6", abundance = "#B64A4A", cooccurrence = "#7A6A9E")
branch_labels <- c(taxonomy = "Taxonomy", abundance = "Abundance", cooccurrence = "Co-occurrence")
heat_colors <- grDevices::colorRampPalette(c("#3D72A4", "#FFFFFF", "#C75A4A"))(201)

draw_heatmap <- function(data, x, y, w, h) {
  limit <- max(.01, data$limit)
  at_mm(x, y, w, h, c(.5, 4.5), c(.5, 20.5))
  figure_text(phenotype_labels[-1], native(1:4), unit(1, "npc") + mm(2.4), 6.5, "bold")
  cases <- c("Anaerostipes", "Escherichia-Shigella", "Gemella")
  for (i in seq_along(data$keys)) {
    row <- data$direction[data$direction$genus_key == data$keys[i], ]
    values <- row$rank_biserial[match(data$classes, row$phenotype_class)]
    colors <- heat_colors[round(101 + 100 * values / limit)]
    yy <- native(21 - i)
    grid.rect(native(1:4), yy, native(1), native(1), gp = gpar(fill = colors, col = "white", lwd = .45))
    for (j in seq_along(values)) {
      rgb <- col2rgb(colors[j]) / 255
      luminance <- sum(c(.2126, .7152, .0722) * ifelse(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)^2.4))
      figure_text(format_direction_value(values[j]), native(j), yy, 5.9,
                  col = if (luminance < .177) "white" else "black")
    }
    figure_text(data$names[i], mm(-1.4), yy, 6.1,
                if (data$names[i] %in% cases) "bold.italic" else "italic", "right")
  }
  grid.rect(unit((seq_along(heat_colors) - .5) / length(heat_colors), "npc"), mm(-2.2),
            unit(1.04 / length(heat_colors), "npc"), mm(1.25), gp = gpar(fill = heat_colors, col = NA))
  figure_text(c(format_direction_value(-limit), "0", format_direction_value(limit)),
              unit(c(0, .5, 1), "npc"), mm(-4.4), 5.8)
  figure_text("Phenotype association score", unit(.5, "npc"), mm(-8), 6.5, "bold")
  popViewport()
}

draw_branches <- function(data, x, y, w, h, labels = FALSE) {
  xmax <- max(.05, data$score_max) * 1.035
  at_mm(x, y, w, h, c(0, xmax), c(.5, 20.5))
  for (i in seq_along(data$keys)) {
    rows <- data$branch[data$branch$genus_key == data$keys[i] & data$branch$segment_value > 0, ]
    grid.rect(native((rows$segment_start + rows$segment_end) / 2), native(21 - i),
              native(rows$segment_value), native(.71),
              gp = gpar(fill = unname(branch_colors[rows$branch]), col = "white", lwd = .4))
    if (labels) figure_text(data$names[i], mm(-1.4), native(21 - i), 6.1, "italic", "right")
  }
  tick <- visible_ticks(c(0, xmax), 5)
  grid.segments(unit(0, "npc"), unit(0, "npc"), unit(1, "npc"), unit(0, "npc"),
                gp = gpar(col = ink, lwd = .8))
  grid.segments(native(tick), unit(0, "npc"), native(tick), mm(-1),
                gp = gpar(col = ink, lwd = .8))
  figure_text(format(tick, trim = TRUE), native(tick), mm(-2.8), 5.8)
  figure_text("Overall association strength", unit(.5, "npc"), mm(-8), 6.5, "bold")
  popViewport()
  figure_legend(branch_labels[data$kinds], branch_colors[data$kinds], x + w / 2, y - 2.4, "square")
}
