library(qshap)

# The Python package uses the same fitted model and hand-calculated reference table.
# R CMD check runs in tests/. Rscript also supports running this file directly.
fixtures <- "fixtures"
if (!dir.exists(fixtures)) {
  script <- grep("^--file=", commandArgs(), value = TRUE)
  test_dir <- if (length(script)) dirname(sub("^--file=", "", script[[1L]])) else "tests"
  fixtures <- file.path(test_dir, "fixtures")
}
model <- xgboost::xgb.load(file.path(fixtures, "xgb-two-features.json"))
cases <- read.delim(file.path(fixtures, "xgb-two-features.tsv"))
rows <- as.matrix(cases[c("a", "b")])
y <- cases$y

# This product distribution is the training background. The duplicated level
# of b has twice the mass. Marginalize the hidden coordinates for each subset.
grid <- as.matrix(expand.grid(a = c(-2, 0, 2, NA_real_), b = c(-1, 1, 1, NA_real_)))
coalitions <- list(empty = integer(), only_a = 1L, only_b = 2L, full = 1:2)
for (name in names(coalitions)) {
  visible <- coalitions[[name]]
  partial <- vapply(seq_len(nrow(rows)), function(i) {
    masked <- grid
    for (column in visible) masked[, column] <- rows[i, column]
    mean(predict(model, masked, outputmargin = TRUE))
  }, numeric(1L))
  stopifnot(all(partial == cases[[name]]))
}

loss <- (y - as.matrix(cases[names(coalitions)]))^2
expected <- cbind((loss[, "only_a"] - loss[, "empty"] + loss[, "full"] - loss[, "only_b"]) / 2,
                  (loss[, "only_b"] - loss[, "empty"] + loss[, "full"] - loss[, "only_a"]) / 2)
local_expected <- -expected / sum((y - mean(y))^2)
sd_expected <- sqrt(length(y)) * apply(local_expected, 2L, sd)
explainer <- gazer(model)
local <- rsq(explainer, rows, y, local = TRUE)
global <- rsq(explainer, rows, y)
stopifnot(identical(dim(local$loss), dim(expected)),
          identical(dim(local$local_rsq), dim(expected)),
          all(lengths(list(local$rsq, global$rsq, local$sd_rsq, global$sd_rsq)) == ncol(rows)),
          max(abs(local$loss - expected)) < 1e-9,
          max(abs(local$local_rsq - local_expected)) < 1e-11,
          max(abs(local$rsq - colSums(local_expected))) < 1e-11,
          max(abs(global$rsq - colSums(local_expected))) < 1e-11,
          max(abs(local$sd_rsq - sd_expected)) < 1e-11,
          max(abs(global$sd_rsq - sd_expected)) < 1e-11)
