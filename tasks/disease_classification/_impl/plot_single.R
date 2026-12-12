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

suppressPackageStartupMessages(library(ggplot2))

manifest <- read.delim("../../manifests/figures.tsv", stringsAsFactors = FALSE, check.names = FALSE)
resolve_input <- function(name) {
  hit <- manifest[manifest$figure_id == "fig03" & manifest$panel_id == "a" &
                  base::basename(manifest$source_path) == name &
                  manifest$status %in% c("copied", "confirmed_existing"), ]
  if (nrow(hit) != 1) stop(paste("Expected one confirmed input:", name))
  file.path("../..", hit$viz_path[[1]])
}
dir.create("outputs/figures", recursive = TRUE, showWarnings = FALSE)
plot_args <- commandArgs(trailingOnly = TRUE)
if (length(plot_args) > 1L || (length(plot_args) == 1L && plot_args[[1]] != "per_disease")) {
  stop("Usage: Rscript plot.R [per_disease]")
}
per_disease_only <- identical(plot_args, "per_disease")

registry <- read.delim(resolve_input("method_registry.tsv"), sep = "\t", check.names = FALSE, stringsAsFactors = FALSE)
if (!all(c("method", "display_name", "display_order", "color") %in% names(registry)) ||
    nrow(registry) != 13L || anyDuplicated(registry$method) || anyDuplicated(registry$display_order)) {
  stop("The method registry is incomplete or duplicated.")
}
registry <- registry[order(as.numeric(registry$display_order)), , drop = FALSE]
methods <- as.character(registry$method)
display_names <- as.character(registry$display_name)
registry$color <- method_ink(registry$method,registry$color)
colors <- stats::setNames(as.character(registry$color), display_names)
label_order <- c("Migraine", "Autism spectrum disorder (ASD)", "Attention deficit/hyperactivity disorder (ADHD)", "Seasonal allergies", "Diabetes", "Small intestinal bacterial overgrowth (SIBO)", "Irritable bowel syndrome (IBS)", "Inflammatory bowel disease (IBD)", "Clostridioides difficile infection (CDI)", "Acid reflux")
category_map <- c("Migraine" = "Neurologic &\nPsychiatric", "Autism spectrum disorder (ASD)" = "Neurologic &\nPsychiatric", "Attention deficit/hyperactivity disorder (ADHD)" = "Neurologic &\nPsychiatric", "Seasonal allergies" = "Immune & Allergic", "Diabetes" = "Cardiometabolic\n& Renal", "Small intestinal bacterial overgrowth (SIBO)" = "GI &\nHepatobiliary", "Irritable bowel syndrome (IBS)" = "GI &\nHepatobiliary", "Inflammatory bowel disease (IBD)" = "GI &\nHepatobiliary", "Clostridioides difficile infection (CDI)" = "GI &\nHepatobiliary", "Acid reflux" = "GI &\nHepatobiliary")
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
expected_seeds <- c(42, 43, 44)

single <- read.delim(resolve_input("single_label_per_disease_metrics.tsv"), check.names = FALSE, stringsAsFactors = FALSE)
if (nrow(single) != 390L || any(!single$method %in% methods) ||
    anyDuplicated(paste(single$disease, single$method, single$seed, sep = "\r"))) {
  stop("Single-label per-disease table has invalid coverage.")
}
for (method in methods) for (disease in unique(single$disease)) {
  part <- single[single$method == method & single$disease == disease, , drop = FALSE]
  if (nrow(part) != 3L || !identical(sort(as.numeric(part$seed)), expected_seeds)) {
    stop(paste("Missing single-label seed for", method, disease))
  }
}

if (!per_disease_only) {
single_macro <- read.delim(resolve_input("single_label_macro_summary.tsv"), check.names = FALSE, stringsAsFactors = FALSE)
if (nrow(single_macro) != 39L || any(!single_macro$method %in% methods) ||
    anyDuplicated(paste(single_macro$method, single_macro$seed, sep = "\r"))) {
  stop("Single-label macro table has invalid coverage.")
}
single_evaluable_flag <- !is.na(single$evaluable) & tolower(as.character(single$evaluable)) == "true"
single_evaluable <- single[single_evaluable_flag, , drop = FALSE]
if (any(is.na(single_evaluable$status) | tolower(as.character(single_evaluable$status)) != "evaluable")) {
  stop("Single-label evaluability status is inconsistent.")
}
single_evaluable$auroc <- as.numeric(single_evaluable$auroc)
if (any(!is.finite(single_evaluable$auroc) | single_evaluable$auroc < 0 | single_evaluable$auroc > 1)) {
  stop("Single-label AUROC contains invalid values.")
}
single_disease_scores <- aggregate(auroc ~ method + disease, data = single_evaluable, FUN = mean)
common_diseases <- sort(unique(as.character(single_disease_scores$disease)))
disease_sets <- split(as.character(single_disease_scores$disease), as.character(single_disease_scores$method))
if (length(disease_sets) != length(methods) ||
    any(!vapply(disease_sets, function(x) setequal(unique(x), common_diseases), logical(1)))) {
  stop("Single-label AUROC disease coverage differs by method.")
}
macro_values <- vapply(methods, function(method) {
  part <- single_macro[single_macro$method == method, , drop = FALSE]
  part$seed <- as.numeric(part$seed)
  if (nrow(part) != 3L || !identical(sort(part$seed), expected_seeds)) {
    stop(paste("Missing single-label macro seed for", method))
  }
  values <- as.numeric(part$single_label_macro_auroc)
  if (any(!is.finite(values) | values < 0 | values > 1)) stop(paste("Invalid single-label AUROC for", method))
  mean(values)
}, numeric(1))
disease_means <- vapply(methods, function(method) {
  mean(single_disease_scores$auroc[single_disease_scores$method == method])
}, numeric(1))
if (any(abs(disease_means - macro_values) > 1e-10)) {
  stop("Single-label macro AUROC differs from the mean across common diseases.")
}
macro_data <- data.frame(method = methods, display_name = display_names, value = as.numeric(macro_values), stringsAsFactors = FALSE)
pinned_names <- c("GutMIM-FT", "P/A-LR")
if (!all(pinned_names %in% macro_data$display_name)) stop("Pinned AUROC methods are missing from the display registry.")
middle <- macro_data[!macro_data$display_name %in% pinned_names, , drop = FALSE]
middle <- middle[order(-middle$value, match(middle$display_name, display_names)), , drop = FALSE]
ordered_names <- c(pinned_names[1], middle$display_name, pinned_names[2])
macro_data <- macro_data[match(ordered_names, macro_data$display_name), , drop = FALSE]
macro_data$display_name <- factor(macro_data$display_name, levels = rev(ordered_names))
single_disease_scores$display_name <- factor(
  display_names[match(single_disease_scores$method, methods)],
  levels = rev(ordered_names)
)
single_ci <- do.call(rbind, lapply(methods, function(method) {
  disease_values <- single_disease_scores$auroc[single_disease_scores$method == method]
  if (length(disease_values) != length(common_diseases)) stop(paste("Incomplete single-label disease values for", method))
  margin <- stats::qt(0.975, df = length(disease_values) - 1) * stats::sd(disease_values) / sqrt(length(disease_values))
  data.frame(method = method, margin = margin)
}))
macro_data$margin <- single_ci$margin[match(macro_data$method, single_ci$method)]
macro_data$lower <- macro_data$value - macro_data$margin
macro_data$upper <- macro_data$value + macro_data$margin
single_x_values <- c(single_disease_scores$auroc, macro_data$lower, macro_data$upper)
single_x_min <- floor((min(single_x_values) - 0.01) * 20) / 20
single_x_max <- ceiling((max(single_x_values) + 0.01) * 20) / 20
single_x_breaks <- seq(ceiling(single_x_min * 10) / 10,
                       min(1, floor(single_x_max * 10) / 10), by = 0.1)
macro_plot <- ggplot() +
  geom_errorbarh(data = macro_data,
                 aes(xmin = lower, xmax = upper, y = display_name, colour = display_name),
                 height = 0.231, linewidth = .35) +
  geom_point(data = single_disease_scores, aes(x = auroc, y = display_name, colour = display_name),
             position = position_jitter(height = 0.08, width = 0, seed = 1), size = .62) +
  geom_point(data = macro_data, aes(x = value, y = display_name, colour = display_name),
             shape = 18, size = 1.35) +
  scale_colour_manual(values = colors, breaks = display_names, drop = FALSE) +
  scale_x_continuous(limits = c(single_x_min, single_x_max), breaks = single_x_breaks,
                     expand = expansion(mult = c(0, 0))) +
  scale_y_discrete(drop = FALSE, expand = expansion(add = .43)) +
  labs(x = "Single-label Macro-AUROC", y = NULL) +
  guides(colour = "none") + theme_classic(base_size = 12.6) +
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
      plot.margin = margin(t = 2, r = 3, b = 2, l = 3)
  )
macro_plot <- macro_plot + theme(text = element_text(family = "sans"),
  axis.text.y = element_text(size = 5,face="plain"), axis.text.x = element_text(size = 6),
  axis.title.x = element_text(size = 7), panel.grid.major.x = element_blank(),plot.margin=margin(6,5,3,4))
ggsave("outputs/figures/fig03a_single_label_auroc.svg", macro_plot,
       width = 54, height = 52, units = "mm", device = svglite::svglite, bg = "white")
}

evaluable <- tolower(as.character(single$evaluable)) == "true"
if (any(evaluable & tolower(as.character(single$status)) != "evaluable")) stop("Single-label evaluability status is inconsistent.")
part <- single[evaluable, , drop = FALSE]
part$auroc <- as.numeric(part$auroc)
if (any(!is.finite(part$auroc) | part$auroc < 0 | part$auroc > 1)) stop("Single-label AUROC contains invalid values.")
results <- aggregate(auroc ~ disease + method, data = part, FUN = mean)
results$display_name <- factor(display_names[match(results$method, methods)], levels = display_names)
results$category <- unname(category_map[as.character(results$disease)])
results$disease <- factor(results$disease, levels = rev(label_order))
results$category <- factor(results$category, levels = category_levels)
present_categories <- category_levels[category_levels %in% as.character(results$category)]
plot <- ggplot(results, aes(x = auroc, y = disease, colour = display_name, shape = display_name)) +
  geom_point(position = position_dodge(width = 0.66), size = .95, stroke = .4) +
  facet_grid(category ~ ., scales = "free_y", space = "free_y", switch = "y") +
  scale_colour_manual(values = colors, breaks = display_names, drop = TRUE) +
  scale_shape_manual(values = shape_values, breaks = display_names, drop = TRUE) +
  scale_x_continuous(breaks = seq(0.5, 1.0, by = 0.1), expand = expansion(mult = c(0, 0.01))) +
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

legend_frame <- data.frame(method=factor(display_names,levels=display_names),x=1,y=1)
legend_plot <- ggplot(legend_frame,aes(x,y,colour=method,shape=method))+geom_point(size=1.6)+
 scale_colour_manual(values=colors,drop=FALSE)+scale_shape_manual(values=shape_values,drop=FALSE)+
 guides(colour=guide_legend(nrow=2,byrow=TRUE),shape=guide_legend(nrow=2,byrow=TRUE))+
 labs(colour=NULL,shape=NULL)+theme_void(base_size=6)+theme(legend.position="top",
 legend.text=element_text(size=6),legend.key.size=grid::unit(2.4,"mm"),legend.margin=margin(0,0,0,0))
tab <- ggplotGrob(legend_plot)
ix <- which(grepl("^guide-box",tab$layout$name)&!vapply(tab$grobs,inherits,logical(1),"zeroGrob"))
stopifnot(length(ix)==1)
s <- slot("figS06legend")
open_panel("figS06legend")
grid::grid.newpage()
grid::grid.draw(tab$grobs[[ix]])
dev.off()
plot_grob <- apply_category_strip_fills(plot, present_categories)

ggsave("outputs/figures/figS06_left_single_label_auroc.svg", plot_grob, width = 90, height = 77, units = "mm", device = svglite::svglite, bg = "white")
