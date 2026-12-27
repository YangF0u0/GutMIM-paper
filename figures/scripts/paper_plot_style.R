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
if (sys.nframe() == 0L) setwd(get_script_dir())

layout_table <- read.delim("../../manifests/layout.tsv", stringsAsFactors = FALSE)
start_paper_plot <- function(figure, launch_dir) {
  args <- commandArgs(trailingOnly = TRUE)
  folder <- if (length(args)) args[1] else "outputs"
  if (!grepl("^(/|[A-Za-z]:)", folder)) folder <- file.path(launch_dir, folder)
  dir.create(folder, recursive = TRUE, showWarnings = FALSE)
  paper_slots <<- layout_table[layout_table$figure_id == figure, ]
  stopifnot(nrow(paper_slots) == 2L)
  paper_width <<- unique(paper_slots$figure_width_mm)
  paper_height <<- unique(paper_slots$figure_height_mm)
  stem <- if (figure == "figS02") "figS02_model_selection" else "figS03_data_ablation"
  png(file.path(folder,paste0(stem,".png")), width=round(paper_width/25.4*600), height=round(paper_height/25.4*600),
      units="px", res=600, pointsize=7, type="cairo", bg="white")
  plot.new()
}
open_panel <- function(id) {
  s <- paper_slots[paste0(paper_slots$figure_id,paper_slots$panel_id)==id, ]
  stopifnot(nrow(s)==1L)
  par(fig=c(s$x_mm/paper_width,(s$x_mm+s$width_mm)/paper_width,
            1-(s$y_mm+s$height_mm)/paper_height,1-s$y_mm/paper_height),new=TRUE,
      family="sans",ps=7,mgp=c(2.2,.55,0),tcl=-.23,lwd=1.33)
}
finish_paper_plot <- function() {
  par(fig=c(0,1,0,1),mar=rep(0,4),new=TRUE)
  plot.new();plot.window(c(0,paper_width),c(paper_height,0),xaxs="i",yaxs="i")
  for (i in seq_len(nrow(paper_slots))) text(paper_slots$x_mm[i]+1,
    paper_slots$y_mm[i]+2,paper_slots$panel_id[i],adj=c(0,.5),font=2,cex=1.1)
  dev.off()
}
