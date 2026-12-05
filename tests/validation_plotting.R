library(qshap)

if (requireNamespace("ggplot2", quietly = TRUE)) {
  local({
    device_file <- tempfile(fileext = ".pdf")
    elbow_file <- tempfile()
    cumulative_file <- tempfile()
    grDevices::pdf(device_file)
    on.exit({
      grDevices::dev.off()
      unlink(c(
        device_file,
        paste0(elbow_file, ".pdf"),
        paste0(cumulative_file, ".pdf")
      ))
    })

    result <- qshap_result(c(0.4, 0.2, 0.1))

    rsq_plot <- plot(result)
    plot(result, type = "elbow", save_name = elbow_file)
    elbow_plot <- ggplot2::last_plot()
    cumulative_plot <- plot(result, type = "cumu", save_name = cumulative_file)

    stopifnot(
      inherits(rsq_plot, "ggplot"),
      identical(rsq_plot$theme$text$family, "sans"),
      identical(rsq_plot$theme$plot.title$face, "bold"),
      identical(rsq_plot$theme$axis.title$face, "bold"),
      identical(rsq_plot$theme$axis.text$face, "plain"),
      grepl("bold", paste(deparse(rsq_plot$labels$title), collapse = "")),
      identical(elbow_plot$labels$title, "Explained variance by top features"),
      identical(elbow_plot$labels$y, "Explained variance"),
      identical(cumulative_plot$labels$title, "Cumulative explained variance by top features"),
      identical(cumulative_plot$labels$y, "Cumulative explained variance"),
      identical(cumulative_plot$layers[[2]]$geom_params$check_overlap, FALSE),
      "label_y" %in% names(cumulative_plot$layers[[2]]$data),
      nrow(cumulative_plot$layers[[2]]$data) == 3L,
      all(grepl("\n", cumulative_plot$layers[[2]]$data$lab, fixed = TRUE)),
      !"inc_threshold" %in% names(formals(qshap:::vis$cumu))
    )

    stopifnot(file.exists(paste0(elbow_file, ".pdf")))
    stopifnot(file.exists(paste0(cumulative_file, ".pdf")))
  })
}


local({
  directory <- tempfile()
  dir.create(directory)
  grDevices::pdf(file.path(directory, "plots.pdf"))
  on.exit({
    grDevices::dev.off()
    unlink(directory, recursive = TRUE)
  })
  prefix <- file.path(directory, "observation")
  raw <- rbind(c(-2, -4), c(-1, 3))
  result <- qshap_result(c(0.2, 0.3), loss = raw, n_samples = 2L)
  plot(result, type = "loss", save_ind = 1L, save_prefix = prefix)
  negative <- ggplot2::last_plot()
  stopifnot(identical(negative$data$value, c(-2, -4)), file.size(paste0(prefix, " 1.pdf")) > 0)
  qshap:::plot_qshap(raw, type = "loss", save_ind = 2L, save_prefix = prefix,
                     color_map_name = "Pastel2")
  signed <- ggplot2::last_plot()
  stopifnot(identical(signed$data$value, c(3, -1)), file.size(paste0(prefix, " 2.pdf")) > 0,
            length(unique(signed$data$fill)) == 2L)
  expect_error <- function(expr, message) {
    err <- tryCatch({ force(expr); NULL }, error = identity)
    stopifnot(inherits(err, "error"), grepl(message, conditionMessage(err), fixed = TRUE))
  }
  for (index in list(0L, -1L, 3L, 1.5, NA_real_, c(1L, 2L))) {
    expect_error(plot(result, type = "loss", save_ind = index, save_prefix = prefix), "save_ind")
  }
  if (requireNamespace("shiny", quietly = TRUE)) {
    app <- plot(result, type = "loss")
    page <- app$httpHandler(list(REQUEST_METHOD = "GET", PATH_INFO = "/", QUERY_STRING = ""))$content
    cutoff_tag <- regmatches(page, regexpr('<input[^>]*id="cutoff"[^>]*>', page))
    stopifnot(length(cutoff_tag) == 1L, grepl('value="-4"', cutoff_tag, fixed = TRUE))
    shiny::testServer(app$serverFuncSource(), {
      session$setInputs(i = 1, horizontal = FALSE, max_feature = 2, cutoff = -4)
      stopifnot(!is.null(output$plt), identical(ggplot2::last_plot()$data$value, c(-2, -4)))
      session$setInputs(i = 2, horizontal = TRUE)
      stopifnot(!is.null(output$plt), identical(ggplot2::last_plot()$data$value, c(3, -1)))
    })
  }
  expect_error(plot(qshap_result(1:2), type = "loss"), "loss matrix")
  expect_error(qshap:::plot_qshap(1:2, type = "heatmap"), "matrix")
  expect_error(qshap:::plot_qshap(1:2, type = "loss"), "matrix")
  stopifnot(identical(sort(qshap:::plot_qshap(raw, type = "heatmap")$data$contribution),
                      sort(as.numeric(raw))))

  values <- c(.1, .4, .2)
  for (field in c("phi_rsq", "contrib", "importance")) {
    legacy <- structure(setNames(list(values), field), class = "qshap_result")
    stopifnot(identical(plot(legacy, model_rsq = FALSE)$data$value, sort(values, decreasing = TRUE)))
  }
  expect_error(plot(structure(list(tag = "old"), class = "qshap_result")), "Cannot find")
  stopifnot(identical(qshap:::plot_qshap(values, type = "elbow"), c(2L, 3L, 1L)))
  for (type in c("rsq", "cumu", "gcorr", "hist", "density")) {
    p <- qshap:::plot_qshap(values, type = type)
    stopifnot(inherits(p, "ggplot"), identical(p$labels$title, plot(qshap_result(values), type = type)$labels$title))
  }
})
