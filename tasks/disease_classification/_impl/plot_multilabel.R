get_script_dir <- function() {
  file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) > 0) {
    return(dirname(normalizePath(
      sub("^--file=", "", file_arg[1]),
      winslash = "/",
      mustWork = TRUE
    )))
  }

  if (requireNamespace("rstudioapi", quietly = TRUE) &&
      rstudioapi::isAvailable()) {
    path <- rstudioapi::getActiveDocumentContext()$path
    if (nzchar(path)) {
      return(dirname(normalizePath(path, winslash = "/", mustWork = TRUE)))
    }
  }

  stop("Cannot determine the current R script directory.")
}

script_dir <- get_script_dir()
if (basename(script_dir) == "_impl") script_dir <- dirname(script_dir)
setwd(script_dir)
source("../../common/plot_style.R",chdir=FALSE)

manifest <- read.delim("../../manifests/figures.tsv", stringsAsFactors = FALSE, check.names = FALSE)
resolve_input <- function(name) {
  hit <- manifest[manifest$figure_id %in% c("fig03", "figS06") &
                  base::basename(manifest$source_path) == name &
                  manifest$status %in% c("copied", "confirmed_existing"), ]
  paths <- unique(hit$viz_path)
  if (length(paths) != 1) stop(paste("Missing or ambiguous input", name))
  file.path("../..", paths[[1]])
}


suppressPackageStartupMessages(library(ggplot2))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0L) args <- "multilabel"
if (length(args) != 1L || !args[[1]] %in% c("candidate", "multilabel", "radar", "per_disease")) {
  stop("Usage: Rscript plot_comparison.R candidate|multilabel|radar|per_disease")
}
stage <- args[[1]]
task_dir <- getwd()
tables_dir <- file.path(task_dir, "tables")
figures_dir <- file.path(task_dir, "outputs", "figures")
dir.create(figures_dir, recursive = TRUE, showWarnings = FALSE)

pending <- identical(stage, "candidate")
source_name <- function(name) {
  if (pending) {
    path <- tools::file_path_sans_ext(name)
    ext <- tools::file_ext(name)
    return(paste0(path, ".pending.", ext))
  }
  name
}
output_name <- function(name) {
  if (pending) {
    path <- tools::file_path_sans_ext(name)
    ext <- tools::file_ext(name)
    return(paste0(path, ".pending.", ext))
  }
  name
}
read_tsv <- function(name) {
  path <- resolve_input(source_name(name))
  if (!file.exists(path)) {
    stop(paste("Required result table is missing:", path))
  }
  read.delim(path, sep = "\t", check.names = FALSE, stringsAsFactors = FALSE,
             na.strings = c("", "NA"), quote = "", comment.char = "")
}
as_number <- function(x) suppressWarnings(as.numeric(as.character(x)))
registry <- read.delim(resolve_input("method_registry.tsv"), sep = "\t", check.names = FALSE, stringsAsFactors = FALSE)
required_registry <- c("method", "display_name", "display_order", "color")
if (!all(required_registry %in% names(registry)) ||
    nrow(registry) != 13L ||
    anyDuplicated(as.character(registry$method)) ||
    anyDuplicated(as.numeric(registry$display_order))) {
  stop("The multilabel method registry is incomplete or duplicated.")
}
registry <- registry[order(as.numeric(registry$display_order)), , drop = FALSE]
methods <- as.character(registry$method)
display_names <- as.character(registry$display_name)
registry$color <- method_ink(registry$method,registry$color)
colors <- stats::setNames(as.character(registry$color), methods)
if (anyNA(colors) || any(!grepl("^#[0-9A-Fa-f]{6}$", colors))) {
  stop("The multilabel method registry contains an invalid color.")
}
category_levels <- c("Neurologic &\nPsychiatric", "Immune & Allergic", "Cardiometabolic\n& Renal", "GI &\nHepatobiliary")
category_colors <- stats::setNames(c("#EFE7F5", "#E5F1E4", "#F8EED5", "#E4EEF5"), category_levels)
shape_values <- stats::setNames(c(16, 17, 15, 18, 3, 7, 8, 0, 1, 2, 4, 5, 6), display_names)
set_strip_background_fill <- function(grob, fill, state) {
  if (isTRUE(state$found)) return(grob)
  if (inherits(grob, "rect") || inherits(grob, "roundrect")) {
    if (is.null(grob$gp)) {
      grob$gp <- grid::gpar(fill = fill)
    } else {
      grob$gp$fill <- fill
    }
    state$found <- TRUE
    return(grob)
  }
  if (!is.null(grob$grobs) && length(grob$grobs) > 0L) {
    for (i in seq_along(grob$grobs)) {
      grob$grobs[[i]] <- set_strip_background_fill(grob$grobs[[i]], fill, state)
      if (isTRUE(state$found)) break
    }
  }
  if (!isTRUE(state$found) && !is.null(grob$children) && length(grob$children) > 0L) {
    for (i in seq_along(grob$children)) {
      grob$children[[i]] <- set_strip_background_fill(grob$children[[i]], fill, state)
      if (isTRUE(state$found)) break
    }
  }
  grob
}
apply_category_strip_fills <- function(plot, categories) {
  plot_grob <- ggplot2::ggplotGrob(plot)
  strip_index <- which(grepl("^strip-l", plot_grob$layout$name))
  if (length(strip_index) != length(categories)) stop("Category strip count does not match the plotted groups.")
  strip_index <- strip_index[order(plot_grob$layout$t[strip_index])]
  for (i in seq_along(strip_index)) {
    state <- new.env(parent = emptyenv())
    state$found <- FALSE
    strip <- set_strip_background_fill(
      plot_grob$grobs[[strip_index[[i]]]],
      unname(category_colors[[categories[[i]]]]),
      state
    )
    if (!isTRUE(state$found)) stop("A category strip background was not found.")
    plot_grob$grobs[[strip_index[[i]]]] <- strip
  }
  plot_grob
}
all_metrics <- c("LRAP", "Precision", "Recall", "Jaccard",
                 "Complete detection", "Exact match")
metrics <- setdiff(all_metrics, "Exact match")

save_plot <- function(plot, filename, width, height) {
  outputs <- c(multilabel_macro_auroc.png = "fig03b_multilabel_auroc.svg",
               multilabel_metrics_radar.png = "fig03c_multilabel_radar.svg",
               supplementary_multilabel_per_disease_metrics.png = "figS06_right_multilabel_auroc.svg")
  if (!filename %in% names(outputs)) stop(paste("Unexpected plot", filename))
  dir.create("outputs/figures", recursive = TRUE, showWarnings = FALSE)
  if (inherits(plot, "ggplot") && !grepl("radar",filename)) {
    plot <- plot + theme(text = element_text(family = "sans"),
      axis.text.y = element_text(size = 5,face="plain"), axis.text.x = element_text(size = 6),
      plot.margin=margin(6,5,3,4),axis.title = element_text(size = 7), axis.title.x = element_text(size = 7),
      legend.text = element_text(size = 5), legend.key.width = grid::unit(3, "mm"),
      legend.key.height = grid::unit(2, "mm"))
  }
  dims <- if (grepl("^supplementary", filename)) c(90, 77) else if (grepl("radar",filename)) c(72, 48) else c(54, 52)
  ggplot2::ggsave(file.path("outputs/figures", outputs[[filename]]), plot,
                  width = dims[1], height = dims[2], units = "mm",
                  device = svglite::svglite, bg = "white")
}

plot_macro_auroc <- function() {
  data <- read_tsv("multilabel_summary.tsv")
  summary_required <- c("method", "seed", "common_axis_macro_auroc")
  if (!all(summary_required %in% names(data))) stop("Multilabel summary lacks required AUROC fields.")
  data$seed <- as_number(data$seed)
  data$common_axis_macro_auroc <- as_number(data$common_axis_macro_auroc)
  expected_seeds <- c(42, 43, 44)
  summary_keys <- paste(as.character(data$method), data$seed, sep = "\r")
  expected_summary <- as.vector(outer(methods, expected_seeds, paste, sep = "\r"))
  if (nrow(data) != length(methods) * length(expected_seeds) || anyDuplicated(summary_keys) ||
      !setequal(summary_keys, expected_summary) || any(!is.finite(data$common_axis_macro_auroc)) ||
      any(data$common_axis_macro_auroc < 0 | data$common_axis_macro_auroc > 1)) {
    stop("Multilabel summary must contain three valid seeds for every registered method.")
  }
  macro_values <- vapply(methods, function(method) {
    part <- data[data$method == method, , drop = FALSE]
    if (!identical(sort(part$seed), expected_seeds)) stop(paste("Missing AUROC seed for", method))
    mean(part$common_axis_macro_auroc)
  }, numeric(1))

  single <- read_tsv("single_label_per_disease_metrics.tsv")
  single_required <- c("method", "seed", "disease", "auroc", "evaluable", "status")
  if (!all(single_required %in% names(single))) stop("Single-label per-disease table lacks required fields.")
  single$seed <- as_number(single$seed)
  single_evaluable_flag <- !is.na(single$evaluable) & tolower(as.character(single$evaluable)) == "true"
  single_evaluable <- single[single_evaluable_flag, , drop = FALSE]
  single_evaluable$auroc <- as_number(single_evaluable$auroc)
  common_diseases <- sort(unique(as.character(single_evaluable$disease)))
  if (length(common_diseases) != 7L ||
      any(is.na(single_evaluable$status) | tolower(as.character(single_evaluable$status)) != "evaluable") ||
      any(!single_evaluable$method %in% methods) ||
      any(!single_evaluable$seed %in% expected_seeds) ||
      any(!is.finite(single_evaluable$auroc) | single_evaluable$auroc < 0 | single_evaluable$auroc > 1)) {
    stop("Single-label common-disease reference set is invalid.")
  }
  expected_single <- expand.grid(method = methods, disease = common_diseases, seed = expected_seeds,
                                 stringsAsFactors = FALSE)
  single_keys <- paste(single_evaluable$method, single_evaluable$disease, single_evaluable$seed, sep = "\r")
  expected_single_keys <- paste(expected_single$method, expected_single$disease, expected_single$seed, sep = "\r")
  if (nrow(single_evaluable) != nrow(expected_single) || anyDuplicated(single_keys) ||
      !setequal(single_keys, expected_single_keys)) {
    stop("Single-label common-disease table has incomplete method, disease, or seed coverage.")
  }

  per_disease <- read_tsv("multilabel_per_disease_metrics.tsv")
  disease_required <- c("method", "seed", "disease", "auroc")
  if (!all(disease_required %in% names(per_disease)) ||
      nrow(per_disease) != length(methods) * length(expected_seeds) * 10L) {
    stop("Multilabel per-disease table has incomplete coverage.")
  }
  per_disease$seed <- as_number(per_disease$seed)
  per_disease$auroc <- as_number(per_disease$auroc)
  disease_keys <- paste(per_disease$method, per_disease$disease, per_disease$seed, sep = "\r")
  diseases <- sort(unique(as.character(per_disease$disease)))
  expected_disease <- expand.grid(method = methods, disease = diseases, seed = expected_seeds,
                                  stringsAsFactors = FALSE)
  expected_disease_keys <- paste(expected_disease$method, expected_disease$disease,
                                 expected_disease$seed, sep = "\r")
  if (length(diseases) != 10L || anyDuplicated(disease_keys) || !setequal(disease_keys, expected_disease_keys) ||
      any(!is.finite(per_disease$auroc) | per_disease$auroc < 0 | per_disease$auroc > 1)) {
    stop("Multilabel per-disease table contains invalid keys or AUROC values.")
  }
  per_disease <- per_disease[per_disease$disease %in% common_diseases, , drop = FALSE]
  distribution <- aggregate(auroc ~ method + disease, data = per_disease, FUN = mean)
  distribution_sets <- split(as.character(distribution$disease), as.character(distribution$method))
  if (length(distribution_sets) != length(methods) ||
      any(!vapply(distribution_sets, function(x) setequal(unique(x), common_diseases), logical(1)))) {
    stop("Multilabel AUROC disease coverage differs from the shared single-label set.")
  }
  disease_means <- vapply(methods, function(method) {
    mean(distribution$auroc[distribution$method == method])
  }, numeric(1))
  if (any(abs(disease_means - macro_values) > 1e-10)) {
    stop("Multilabel common-axis macro AUROC differs from the mean across shared diseases.")
  }

  plot_data <- data.frame(
    method = methods,
    display_name = display_names,
    macro_auroc = as.numeric(macro_values),
    stringsAsFactors = FALSE
  )
  pinned_names <- c("GutMIM-FT", "P/A-LR")
  if (!all(pinned_names %in% plot_data$display_name)) stop("Pinned AUROC methods are missing from the display registry.")
  middle <- plot_data[!plot_data$display_name %in% pinned_names, , drop = FALSE]
  middle <- middle[order(-middle$macro_auroc, match(middle$display_name, display_names)), , drop = FALSE]
  ordered_names <- c(pinned_names[1], middle$display_name, pinned_names[2])
  plot_data <- plot_data[match(ordered_names, plot_data$display_name), , drop = FALSE]
  plot_data$display_name <- factor(plot_data$display_name, levels = rev(ordered_names))
  distribution$display_name <- factor(
    display_names[match(distribution$method, methods)],
    levels = rev(ordered_names)
  )
  disease_ci <- do.call(rbind, lapply(methods, function(method) {
    disease_values <- distribution$auroc[distribution$method == method]
    if (length(disease_values) != length(common_diseases)) stop(paste("Incomplete multilabel disease values for", method))
    margin <- stats::qt(0.975, df = length(disease_values) - 1) * stats::sd(disease_values) / sqrt(length(disease_values))
    data.frame(method = method, margin = margin)
  }))
  plot_data$margin <- disease_ci$margin[match(plot_data$method, disease_ci$method)]
  plot_data$lower <- plot_data$macro_auroc - plot_data$margin
  plot_data$upper <- plot_data$macro_auroc + plot_data$margin
  multi_x_values <- c(distribution$auroc, plot_data$lower, plot_data$upper)
  multi_x_min <- floor((min(multi_x_values) - 0.01) * 20) / 20
  multi_x_max <- ceiling((max(multi_x_values) + 0.01) * 20) / 20
  multi_x_breaks <- seq(ceiling(multi_x_min * 10) / 10,
                        min(1, floor(multi_x_max * 10) / 10), by = 0.1)
  display_colors <- stats::setNames(unname(colors[methods]), display_names)
  plot <- ggplot() +
    geom_errorbarh(data = plot_data,
                   aes(xmin = lower, xmax = upper, y = display_name, colour = display_name),
                   height = 0.231, linewidth = .35) +
    geom_point(data = distribution,
               aes(x = auroc, y = display_name, colour = display_name),
               position = position_jitter(height = 0.08, width = 0, seed = 1), size = .62) +
    geom_point(data = plot_data,
               aes(x = macro_auroc, y = display_name, colour = display_name),
               shape = 18, size = 1.35) +
    scale_colour_manual(values = display_colors, breaks = display_names, drop = FALSE) +
    scale_x_continuous(limits = c(multi_x_min, multi_x_max), breaks = multi_x_breaks,
                       expand = expansion(mult = c(0, 0.1))) +
    scale_y_discrete(drop = FALSE, expand = expansion(add = .43)) +
    labs(x = "Multi-label Macro-AUROC", y = NULL) +
    guides(colour = "none") +
    theme_classic(base_size = 12.6) +
    theme(
        axis.text.y = element_text(size = 11.55, face = "bold"),
        axis.text.x = element_text(size = 12.13, face = "bold"),
        axis.title.x = element_text(size = 13.23, face = "bold"),
        axis.line = element_line(linewidth = 0.525),
        axis.ticks = element_line(linewidth = 0.525),
        panel.grid.major.x = element_line(colour = "#E7E7E7", linewidth = 0.525),
        panel.grid.minor.x = element_blank(),
        panel.grid.major.y = element_blank(),
        panel.grid.minor.y = element_blank(),
        plot.title = element_text(face = "bold"),
        plot.margin = margin(t = 2, r = 6, b = 2, l = 3)
    )
  save_plot(plot, "multilabel_macro_auroc.png", width = 6.5, height = 6.2)
}
plot_radar <- function() {
  data <- read_tsv("multilabel_radar_metrics.tsv")
  required <- c("method", "display_name", "display_order", "color", "seed", "metric", "value",
                "valid_sample_count", "valid_subject_count", "label_space", "label_count",
                "lrap_excluded_full_positive_sample_count", "sample_population", "metric_definition",
                "score_source", "threshold_source", "subject_aggregation")
  if (!all(required %in% names(data))) stop("Radar table lacks required result fields.")
  data$seed <- as_number(data$seed)
  data$value <- as_number(data$value)
  data$valid_sample_count <- as_number(data$valid_sample_count)
  data$valid_subject_count <- as_number(data$valid_subject_count)
  data$label_count <- as_number(data$label_count)
  data$lrap_excluded_full_positive_sample_count <- as_number(data$lrap_excluded_full_positive_sample_count)
  expected_seeds <- c(42, 43, 44)
  actual <- paste(as.character(data$method), as.character(data$metric), data$seed, sep = "\r")
  expected <- as.vector(outer(as.vector(outer(methods, all_metrics, paste, sep = "\r")), expected_seeds, paste, sep = "\r"))
  if (nrow(data) != length(methods) * length(all_metrics) * length(expected_seeds) ||
      anyDuplicated(actual) || !setequal(actual, expected) ||
      any(!is.finite(data$value) | data$value < 0 | data$value > 1) ||
      any(!is.finite(data$valid_sample_count) | data$valid_sample_count < 1) ||
      any(!is.finite(data$valid_subject_count) | data$valid_subject_count < 1) ||
      any(!is.finite(data$label_count) | data$label_count != 10)) {
    stop("Radar table must contain six valid metrics and three seeds for every method.")
  }
  aggregated <- vector("list", length(methods) * length(metrics))
  i <- 1L
  for (method in methods) for (metric in metrics) {
    part <- data[as.character(data$method) == method & as.character(data$metric) == metric, , drop = FALSE]
    part <- part[order(part$seed), , drop = FALSE]
    if (!identical(part$seed, expected_seeds)) stop(paste("Missing radar seed for", method, metric))
    for (field in c("valid_sample_count", "valid_subject_count", "label_space", "label_count",
                    "lrap_excluded_full_positive_sample_count", "sample_population", "metric_definition",
                    "score_source", "threshold_source", "subject_aggregation")) {
      if (length(unique(part[[field]])) != 1L) stop(paste("Radar metadata differs by seed:", field))
    }
    row <- part[1, , drop = FALSE]
    row$value <- mean(part$value)
    aggregated[[i]] <- row
    i <- i + 1L
  }
  data <- do.call(rbind, aggregated)
  if (any(data$display_name != display_names[match(data$method, methods)]) ||
      any(as.numeric(data$display_order) != match(data$method, methods))) {
    stop("Radar method display metadata differs from the authoritative registry.")
  }
  label_spaces <- unique(as.character(data$label_space))
  if (length(label_spaces) != 1L || !nzchar(label_spaces[[1]])) stop("Radar methods do not share the same ten-label space.")
  for (metric in metrics) {
    part <- data[as.character(data$metric) == metric, , drop = FALSE]
    if (length(unique(part$valid_sample_count)) != 1L ||
        length(unique(part$valid_subject_count)) != 1L ||
        length(unique(part$lrap_excluded_full_positive_sample_count)) != 1L) {
      stop(paste("Radar evaluation population differs by method for", metric))
    }
  }
  precision_counts <- data$valid_sample_count[as.character(data$metric) == "Precision"]
  lrap_counts <- data$valid_sample_count[as.character(data$metric) == "LRAP"]
  excluded_counts <- data$lrap_excluded_full_positive_sample_count[as.character(data$metric) == "LRAP"]
  if (length(unique(lrap_counts)) != 1L || length(unique(precision_counts)) != 1L ||
      length(unique(excluded_counts)) != 1L || lrap_counts[[1]] != precision_counts[[1]] - excluded_counts[[1]]) {
    stop("LRAP must exclude exactly the full-positive samples from the K>=2 cohort.")
  }

  data$method <- factor(as.character(data$method), levels = methods)
  data$metric <- factor(as.character(data$metric), levels = metrics)
  data$axis_index <- as.integer(data$metric)
  angles <- pi / 2 - 2 * pi * (seq_along(metrics) - 1) / length(metrics)
  data$x <- data$value * cos(angles[data$axis_index])
  data$y <- data$value * sin(angles[data$axis_index])
  closed <- do.call(rbind, lapply(split(data, data$method), function(part) {
    part <- part[order(part$axis_index), , drop = FALSE]
    rbind(part, part[1, , drop = FALSE])
  }))
  other_closed <- closed[as.character(closed$method) != "GutMIM-FT", , drop = FALSE]
  gutmim_closed <- closed[as.character(closed$method) == "GutMIM-FT", , drop = FALSE]
  other_points <- data[as.character(data$method) != "GutMIM-FT", , drop = FALSE]
  gutmim_points <- data[as.character(data$method) == "GutMIM-FT", , drop = FALSE]
  ring_angles <- seq(0, 2 * pi, length.out = 181)
  radial_grid <- do.call(rbind, lapply(seq(0.2, 1.0, by = 0.2), function(radius) {
    data.frame(radius = radius, x = radius * cos(ring_angles), y = radius * sin(ring_angles))
  }))
  axis_lines <- data.frame(x = 0, y = 0, xend = cos(angles), yend = sin(angles))
  tick_values <- seq(0.2, 1.0, by = 0.2)
  tick_labels <- data.frame(x = rep(0.035, length(tick_values)), y = tick_values,
                            label = sprintf("%.1f", tick_values))
  axis_labels <- data.frame(x = 1.12 * cos(angles), y = 1.22 * sin(angles),
                            label = c("LRAP", "Precision", "Recall", "Jaccard", "Complete\ndetection"))
  axis_labels$hjust <- ifelse(axis_labels$x < -0.08, 1, ifelse(axis_labels$x > 0.08, 0, 0.5))
  legend_colors <- stats::setNames(unname(colors[methods]), methods)
  legend_labels <- stats::setNames(display_names, methods)
  # 前三行每行3个，第四行4个
  stopifnot(length(methods) == 13L)

  blank <- c(".blank1", ".blank2", ".blank3")

  legend_order <- methods

  legend_colors <- c(
    legend_colors,
    stats::setNames(rep(NA_character_, 3), blank)
  )

  legend_labels <- c(
    legend_labels,
    stats::setNames(rep("", 3), blank)
  )
  radar <- ggplot() +
    geom_path(data = radial_grid, aes(x = x, y = y, group = radius), colour = "#DEDEDE", linewidth = .23) +
    geom_segment(data = axis_lines, aes(x = x, y = y, xend = xend, yend = yend), inherit.aes = FALSE, colour = "#D8D8D8", linewidth = 0.35) +
    geom_text(data = tick_labels, aes(x = x, y = y, label = label), inherit.aes = FALSE, hjust = 0, vjust = 1, colour = "#555555", size = 1.78) +
    geom_path(data = other_closed, aes(x = x, y = y, group = method, colour = method), linewidth = .23, lineend = "round") +
    geom_path(data = gutmim_closed, aes(x = x, y = y, group = method, colour = method), linewidth = .45, lineend = "round") +
    geom_point(data = other_points, aes(x = x, y = y, colour = method), size = .55) +
    geom_point(data = gutmim_points, aes(x = x, y = y, colour = method), size = .85) +
    geom_text(data = axis_labels, aes(x = x, y = y, label = label, hjust = hjust), inherit.aes = FALSE, colour = "#303030", size = 2.0) +
    scale_colour_manual(
      values = legend_colors,
      limits = legend_order,
      breaks = legend_order,
      labels = legend_labels[legend_order],
      drop = FALSE
    ) +
    coord_equal(xlim = c(-1.38, 1.38), ylim = c(-1.38, 1.38), expand = FALSE, clip = "off") +
    labs(x = NULL, y = NULL, colour = NULL) +
    guides(
      colour = guide_legend(
        ncol = 4,
        byrow = TRUE,
        override.aes = list(
          linewidth = 0.9,
          size = .8
        )
      )
    ) +
    theme_void(base_size = 13) +
    theme(
      legend.position = "top",
      legend.justification = "center",
      legend.box.just = "center",
      legend.box = "horizontal",

      legend.text = element_text(size = 5),
      legend.key.width=grid::unit(2,"mm"),legend.margin=margin(0,0,0,0),legend.box.spacing=grid::unit(0,"mm"),
      legend.key.height=grid::unit(2,"mm"),

      legend.spacing.x = grid::unit(0.04, "lines"),
      legend.spacing.y = grid::unit(0.01, "lines"),

      plot.margin = margin(t = 1, r = 2, b = 1, l = 2)
    )
  save_plot(radar+theme(legend.position="none"), "multilabel_metrics_radar.png", width = 7, height = 7)
}
plot_multilabel_per_disease <- function() {
  data <- read_tsv("multilabel_per_disease_metrics.tsv")
  required <- c("method", "seed", "disease", "fixed_order", "auroc", "status")
  if (!all(required %in% names(data)) || nrow(data) != length(methods) * 3L * 10L) {
    stop("Multilabel per-disease table has incomplete coverage.")
  }
  data$seed <- as_number(data$seed)
  data$auroc <- as_number(data$auroc)
  if (anyDuplicated(paste(data$disease, data$method, data$seed, sep = "\r")) ||
      any(!data$method %in% methods) || any(!data$seed %in% c(42, 43, 44)) ||
      any(!is.finite(data$auroc) | data$auroc < 0 | data$auroc > 1)) {
    stop("Multilabel per-disease table contains invalid keys or AUROC values.")
  }
  for (method in methods) for (disease in unique(data$disease)) {
    part <- data[data$method == method & data$disease == disease, , drop = FALSE]
    if (nrow(part) != 3L || !identical(sort(part$seed), c(42, 43, 44))) {
      stop(paste("Missing multilabel per-disease seed for", method, disease))
    }
  }
  averaged <- aggregate(auroc ~ disease + method + fixed_order, data = data, FUN = mean)
  category_map <- c(
    "Migraine" = "Neurologic &\nPsychiatric",
    "Autism spectrum disorder (ASD)" = "Neurologic &\nPsychiatric",
    "Attention deficit/hyperactivity disorder (ADHD)" = "Neurologic &\nPsychiatric",
    "Seasonal allergies" = "Immune & Allergic", "Diabetes" = "Cardiometabolic\n& Renal",
    "Small intestinal bacterial overgrowth (SIBO)" = "GI &\nHepatobiliary",
    "Irritable bowel syndrome (IBS)" = "GI &\nHepatobiliary",
    "Inflammatory bowel disease (IBD)" = "GI &\nHepatobiliary",
    "Clostridioides difficile infection (CDI)" = "GI &\nHepatobiliary",
    "Acid reflux" = "GI &\nHepatobiliary")
averaged$display_name <- factor(display_names[match(averaged$method, methods)], levels = display_names)
  averaged$category <- unname(category_map[as.character(averaged$disease)])
  averaged$disease <- factor(as.character(averaged$disease), levels = rev(unique(as.character(data$disease[order(as_number(data$fixed_order))]))))
  averaged$category <- factor(averaged$category, levels = category_levels)
  present_categories <- category_levels[category_levels %in% as.character(averaged$category)]
  plot <- ggplot(averaged, aes(x = auroc, y = disease, colour = display_name, shape = display_name)) +
    geom_point(position = position_dodge(width = 0.66), size = .95, stroke = .4) +
    facet_grid(category ~ ., scales = "free_y", space = "free_y", switch = "y") +
    scale_colour_manual(values = stats::setNames(unname(colors[methods]), display_names), breaks = display_names, drop = TRUE) +
    scale_shape_manual(values = shape_values, breaks = display_names, drop = TRUE) +
    scale_x_continuous(breaks = seq(0.5, 1, by = 0.1), expand = expansion(mult = c(0, 0.01)) ) +
    coord_cartesian(xlim = c(0.5, 1.0)) +
    labs(x = "AUROC", y = NULL, colour = NULL, shape = NULL) + theme_classic(base_size = 10) +
    guides(colour = guide_legend(nrow = 2, byrow = TRUE, override.aes = list(shape = unname(shape_values[display_names]))), shape = "none") +
    theme(legend.position = "bottom", legend.box = "vertical", strip.placement = "outside",
          strip.background = element_rect(fill = "#EFE7F5", colour = NA),
          strip.text.y.left = element_text(angle = 0, face = "bold", size = 8),
          axis.text.y = element_text(size = 8), panel.grid.major.x = element_line(colour = "#E7E7E7"),
          panel.grid.major.y = element_line(colour = "#F0F0F0"), panel.spacing.y = grid::unit(0.08, "lines"))

plot <- compact(plot)+scale_y_discrete(labels=function(x)vapply(x,function(v)paste(strwrap(v,width=31),collapse="\n"),character(1)))+theme(legend.position="none",strip.text.y.left=element_text(size=5,angle=0),
  axis.text.y=element_text(size=5),plot.margin=margin(2,7,4,2))
plot_grob <- apply_category_strip_fills(plot, present_categories)
  save_plot(plot_grob, "supplementary_multilabel_per_disease_metrics.png", width = 12, height = 8)
}
if (stage %in% c("candidate", "multilabel")) {
  plot_macro_auroc()
}
if (stage %in% c("candidate", "multilabel", "radar")) {
  plot_radar()
}


if (stage %in% c("multilabel", "per_disease")) plot_multilabel_per_disease()

# Single color key for the two panels of the multi-label analysis.
stopifnot(length(display_names)==13L,!anyDuplicated(display_names))
svglite::svglite("outputs/figures/fig03c_methods.svg",width=72/25.4,height=18/25.4,pointsize=6,bg="white")
par(mar=rep(0,4),xaxs="i",yaxs="i",family="sans")
plot.new()
plot.window(c(0,72),c(0,18))
key_columns <- rep(seq_len(4), length.out = length(display_names))
key_rows <- (seq_along(display_names) - 1L) %/% 4L + 1L
label_widths <- strwidth(display_names, units = "user", cex = .90)
column_widths <- vapply(seq_len(4), function(j) max(label_widths[key_columns == j]) + 2.25, numeric(1))
left <- 4.5
gap <- min(1.6, (72 - left - .6 - sum(column_widths)) / 3)
stopifnot(gap >= .45)
column_x <- left + c(0, cumsum(head(column_widths, -1) + gap))
for (i in seq_along(display_names)) {
  x <- column_x[key_columns[i]]
  y <- c(15, 11, 7, 3)[key_rows[i]]
  rect(x, y - .75, x + 1.5, y + .75, col = unname(colors[methods[i]]), border = NA)
  text(x + 2.25, y, display_names[i], cex = .90, adj = c(0, .5))
}
dev.off()
