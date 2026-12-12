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
if (sys.nframe() == 0L) script_dir <- get_script_dir()
if (basename(script_dir) == "_impl") script_dir <- dirname(script_dir)
setwd(script_dir)

suppressPackageStartupMessages(library(ggplot2))
manifest <- read.delim("../../manifests/figures.tsv", stringsAsFactors = FALSE)
layout_table <- read.delim("../../manifests/layout.tsv", stringsAsFactors = FALSE)
input <- function(name) {
  hit <- manifest[basename(manifest$source_path) == basename(name) &
    manifest$status %in% c("copied","confirmed_existing"), ]
  paths <- unique(hit$viz_path)
  if (length(paths) != 1L) stop("Ambiguous or missing manifest input ",name)
  path <- file.path("../..",paths)
  stopifnot(file.exists(path))
  path
}
slot <- function(id) {
  idx <- match(id, paste0(layout_table$figure_id,layout_table$panel_id))
  stopifnot(!is.na(idx))
  layout_table[idx,]
}
open_panel <- function(id) {
  s <- slot(id)
  svglite::svglite(file.path("../..",s$path),width=s$width_mm/25.4,
    height=s$height_mm/25.4,pointsize=7,bg="white")
  par(family="sans", ps=7, mgp=c(2.2,.55,0), tcl=-.23, lwd=1.33)
}
compact <- function(p) {
  p + theme(text=element_text(family="sans",size=7),
    axis.title=element_text(size=7),axis.title.x=element_text(size=7),axis.title.y=element_text(size=7),
    axis.text=element_text(size=6),axis.text.x=element_text(size=6),axis.text.y=element_text(size=6),
    plot.title=element_text(size=7, hjust=.5),plot.caption=element_text(size=7,hjust=.5),
    strip.text=element_text(size=6),legend.title=element_text(size=6),
    legend.text=element_text(size=6),legend.justification="center",legend.box.just="center",
    legend.spacing.x=grid::unit(.7,"mm"),legend.spacing.y=grid::unit(.2,"mm"),
    legend.margin=margin(0,0,0,0),legend.box.spacing=grid::unit(.5,"mm"),
    legend.key.size=grid::unit(2.3,"mm"),axis.ticks.length=grid::unit(1,"mm"),
    plot.margin=margin(7,4,3,4))
}
save_panel <- function(id,p,style=TRUE) {
  s <- slot(id)
  if(style) p <- compact(p)
  if (id %in% paste0("figS07", letters[1:4])) {
    # Set the physical data frame first. Titles, guides and tick labels use the margins.
    panel_width <- 215
    panel_height <- if (id %in% c("figS07a","figS07b")) 173 else 168
    if (id == "figS07b") {
      ranges <- ggplot_build(p)$layout$panel_params[[1]]
      unit_span <- max(diff(ranges$x.range)/panel_width, diff(ranges$y.range)/panel_height)
      p <- p + coord_equal(xlim=mean(ranges$x.range) + c(-.5,.5)*unit_span*panel_width,
                           ylim=mean(ranges$y.range) + c(-.5,.5)*unit_span*panel_height,
                           expand=FALSE, clip="off")
    }
    open_panel(id)
    on.exit(dev.off())
    tab <- ggplotGrob(p)
    area <- tab$layout[tab$layout$name=="panel",]
    stopifnot(nrow(area)==1)
    col <- area$l
    row <- area$t
    bp <- function(n) grid::unit(n, "bigpts")
    tab$widths[1] <- bp(33) - sum(tab$widths[2:(col-1)])
    tab$heights[1] <- bp(20) - sum(tab$heights[2:(row-1)])
    tab$widths[col] <- bp(panel_width)
    tab$heights[row] <- bp(panel_height)
    tab$respect <- FALSE
    tab <- gtable::gtable_add_cols(tab, grid::unit(1,"null"))
    tab <- gtable::gtable_add_rows(tab, grid::unit(1,"null"))
    grid::grid.newpage()
    grid::grid.draw(tab)
    return(invisible(NULL))
  }
  ggsave(file.path("../..",s$path),p,width=s$width_mm,height=s$height_mm,units="mm",
    device=svglite::svglite,bg="white")
}


method_ink <- function(method, original) {
  reg <- read.delim(input("method_registry.tsv"),stringsAsFactors=FALSE)
  pal <- setNames(reg$color,reg$display_name)
  pal[c("GutMIM-FT","GutMIM-Rand","MGM","MGM2","Waypoint","GUT-FORMer","DeepMicro","RF")] <-
    c("#B74749","#5E7B95","#5C95BB","#91BBD4","#64ABA4","#CCB56E","#78A97D","#A18DB9")
  pal["GutFormer"] <- pal["GUT-FORMer"]
  pal["PhyloSpec"] <- pal["Phylo-Spec"]
  pal["P/A-LR"] <- "#6B7280"
  pal["Taxa-PA-LR"] <- pal["P/A-LR"]
  new <- unname(pal[method])
  ifelse(is.na(new),original,new)
}
