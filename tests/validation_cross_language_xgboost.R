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

shapley <- function(v) {
  cbind((v[, "only_a"] - v[, "empty"] + v[, "full"] - v[, "only_b"]) / 2,
        (v[, "only_b"] - v[, "empty"] + v[, "full"] - v[, "only_a"]) / 2)
}
scores <- as.matrix(cases[names(coalitions)])
base <- 0.5  # Initial prediction stored in this fitted model.
exact_loss <- shapley((y - scores)^2)
explainer <- gazer(model)
quadratic <- qshap:::T2(rows, explainer$tree_summaries[[1L]], explainer$store_v_invc, explainer$store_z)
stopifnot(max(abs(quadratic - shapley((scores - base)^2))) < 1e-11)

# XGBoost returns first-order contributions in single precision. Bound that
# error by one float32 spacing at the fixture's score scale and propagate
# the measured error through the linear term of the squared loss.
native <- predict(model, rows, predcontrib = TRUE)
first_error <- native[, seq_len(ncol(rows)), drop = FALSE] - shapley(scores)
spacing <- 2^(floor(log2(max(abs(scores)))) - 23)
stopifnot(max(abs(first_error)) <= spacing)
loss_delta <- -2 * (y - base) * first_error
local_expected <- -(exact_loss + loss_delta) / sum((y - mean(y))^2)
sd_expected <- sqrt(length(y)) * apply(local_expected, 2L, sd)
local <- rsq(explainer, rows, y, local = TRUE)
global <- rsq(explainer, rows, y)
stopifnot(identical(dim(local$loss), dim(exact_loss)),
          identical(dim(local$local_rsq), dim(exact_loss)),
          all(lengths(list(local$rsq, global$rsq, local$sd_rsq, global$sd_rsq)) == ncol(rows)),
          max(abs(local$loss - exact_loss - loss_delta)) < 1e-9,
          max(abs(local$local_rsq - local_expected)) < 1e-11,
          max(abs(local$rsq - colSums(local_expected))) < 1e-11,
          max(abs(global$rsq - colSums(local_expected))) < 1e-11,
          max(abs(local$sd_rsq - sd_expected)) < 1e-11,
          max(abs(global$sd_rsq - sd_expected)) < 1e-11)
