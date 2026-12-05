output <- commandArgs(trailingOnly = TRUE)
stopifnot(length(output) == 1L)

coverage <- covr::package_coverage(
  type = "tests",
  quiet = FALSE,
  clean = FALSE,
  install_path = file.path(output, "qshap-covr")
)
print(coverage)

report_dir <- file.path(output, "qshap-coverage")
dir.create(report_dir, recursive = TRUE, showWarnings = FALSE)
covr::to_cobertura(coverage, file.path(report_dir, "coverage.xml"))

lines <- covr::tally_coverage(coverage)
groups <- list(R = startsWith(lines$filename, "R/"),
               "C++" = startsWith(lines$filename, "src/"))
badge_files <- c("r-badge.json", "cpp-badge.json")
summary <- c("### Test coverage", "",
             "| Source | Covered lines | Line coverage |", "| --- | ---: | ---: |")
for (i in seq_along(groups)) {
  source <- names(groups)[i]
  values <- lines$value[groups[[i]]]
  covered <- sum(values > 0L)
  total <- length(values)
  if (total == 0L || covered == 0L) {
    stop("Missing coverage for ", source, call. = FALSE)
  }
  percent <- sprintf("%.2f%%", 100 * covered / total)
  jsonlite::write_json(
    list(schemaVersion = 1L, label = paste(source, "coverage"),
         message = percent, color = "2875cb"),
    file.path(report_dir, badge_files[i]), auto_unbox = TRUE, pretty = TRUE
  )
  summary <- c(summary, sprintf("| %s | %d / %d | %s |", source, covered, total, percent))
}

summary_file <- Sys.getenv("GITHUB_STEP_SUMMARY")
if (nzchar(summary_file)) {
  cat(summary, "", sep = "\n", file = summary_file, append = TRUE)
}
