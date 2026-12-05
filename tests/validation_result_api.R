library(qshap)

values <- matrix(c(0.1, 0.2, -0.05, 0.15), nrow = 2L)
result <- qshap_result(colSums(values), feature_names = c("a", "b"),
                       n_samples = 2L, local_rsq = values)
before <- serialize(result, NULL)
stopifnot(
  identical(class(result), "qshap_result"),
  identical(local_rsq(result), `colnames<-`(values, c("a", "b"))),
  identical(serialize(result, NULL), before),
  isTRUE(all.equal(unname(colSums(local_rsq(result))), unname(result$rsq))),
  inherits(summary(result), "summary.qshap_result")
)
device <- tempfile(fileext = ".pdf")
grDevices::pdf(device)
stopifnot(
  inherits(plot(result), "ggplot"),
  inherits(qshap:::plot_qshap(result), "ggplot")
)
grDevices::dev.off()
unlink(device)

expect_error <- function(expr, pattern) {
  error <- tryCatch({ force(expr); NULL }, error = identity)
  stopifnot(inherits(error, "error"), grepl(pattern, conditionMessage(error)))
}
expect_error(local_rsq(list()), "Q-SHAP result")
expect_error(local_rsq(qshap_result(c(0.1, 0.2))), "local = TRUE")
broken <- result
broken$local_rsq <- matrix(0, 2, 3)
expect_error(local_rsq(broken), "one column per feature")
broken <- result
broken$feature_names <- "a"
expect_error(local_rsq(broken), "feature labels")

loss_matrix <- cbind(unused = c(0, 0, 0), signal = c(2, -1, -4))
local_matrix <- -loss_matrix / 5
printed <- qshap_result(colSums(local_matrix), feature_names = colnames(local_matrix),
                        n_samples = 3L, loss = loss_matrix, local_rsq = local_matrix)
lines <- capture.output(returned <- withVisible(print(printed, n = 1L)))
stopifnot(identical(returned$value, printed), !returned$visible,
          any(grepl("signal", lines)), !any(grepl("unused", lines)),
          any(grepl("1 more features", lines, fixed = TRUE)))

expect_error(qshap_result(1:2, feature_names = "one"), "feature_names")
expect_error(qshap_result(1:2, n_features = 3L), "n_features")
expect_error(qshap_result(1:2, loss = data.frame(a = letters[1:2], b = 1:2)), "numeric matrix")
expect_error(qshap_result(1:2, loss = matrix(1, 3, 1)), "n_features columns")
expect_error(qshap_result(1:2, n_samples = 4L, local_rsq = local_matrix), "n_samples rows")
expect_error(qshap_result(1:2, loss = loss_matrix, local_rsq = local_matrix[1:2, ]),
             "identical dimensions")

set.seed(20261113)
X <- matrix(rnorm(48L * 3L), ncol = 3L,
            dimnames = list(NULL, c("a", "b", "c")))
y <- X[, 1] - X[, 2]
model <- xgboost::xgboost(x = X, y = y, nrounds = 3L, max_depth = 2L,
                          nthread = 1L, verbosity = 0L)
g <- gazer(model)
stopifnot(identical(class(g), "qshap_tree_explainer"))
fitted <- rsq(g, X, y, local = TRUE)
stopifnot(
  identical(class(fitted), class(result)),
  identical(colnames(local_rsq(fitted)), colnames(X)),
  isTRUE(all.equal(unname(colSums(local_rsq(fitted))), unname(fitted$rsq))),
  inherits(get_tree(g), "simple_tree")
)

# The numerical helper remains unclassed; both public entry points return
# the same single result class without changing the numerical fields.
raw <- qshap:::qshap_rsq(g, X, y, local = TRUE)
alias_result <- qshap(g, X, y, local = TRUE)
stopifnot(
  is.list(raw), !is.object(raw),
  isTRUE(all.equal(unname(raw$rsq), unname(fitted$rsq))),
  identical(raw$loss, fitted$loss),
  identical(raw$local_rsq, fitted$local_rsq),
  identical(class(alias_result), "qshap_result"),
  identical(alias_result, fitted),
  is.function(getS3method("plot", "qshap_result"))
)

# Both sampling interfaces must describe exactly the rows used for R-squared.
set.seed(73L)
idx <- sample.int(nrow(X), 13L)
reference <- rsq(g, X[idx, , drop = FALSE], y[idx], local = TRUE)
by_count <- rsq(g, X, y, nsample = 13L, nfrac = 0.9, random_state = 73L, local = TRUE)
by_fraction <- qshap(g, X, y, nfrac = 0.28, random_state = 73L, local = TRUE)
for (sampled in list(by_count, by_fraction)) {
  stopifnot(
    identical(sampled$n_samples, 13L),
    identical(qshap:::validate_qshap_result(sampled), sampled),
    isTRUE(all.equal(sampled, reference, tolerance = 1e-12))
  )
}
global <- rsq(g, X, y, nsample = 13L, random_state = 73L, sd_out = FALSE)
stopifnot(identical(global$n_samples, 13L), is.null(global$sd_rsq),
          isTRUE(all.equal(global$rsq, reference$rsq)))

for (size in list(0, 1, -1, 2.5, nrow(X), NA_integer_, Inf, c(3, 4))) {
  expect_error(rsq(g, X, y, nsample = size), "nsample")
}
for (fraction in list(0, 1, NA_real_, Inf, c(0.3, 0.5), 0.01, 0.03)) {
  expect_error(rsq(g, X, y, nfrac = fraction), "nfrac")
}
expect_error(rsq(g, X[1L, , drop = FALSE], y[1L]), "at least two")
expect_error(rsq(g, X, y[-1L], nsample = 13L), "one value per row")
expect_error(rsq(g, X, rep(1, nrow(X))), "zero variance")
constant_subset <- y
constant_subset[idx] <- 0.1
expect_error(rsq(g, X, constant_subset, nsample = 13L, random_state = 73L,
                 local = TRUE), "zero variance")
expect_error(rsq(g, X, replace(y, 1L, NA_real_)), "finite")

# Uneven chunks must preserve local row order and global sufficient statistics.
stopifnot(
  qshap:::qshap_worker_count(4L, 2L, max_core = 4L) == 2L,
  qshap:::qshap_worker_count(-1L, 13L, max_core = 4L) == 4L,
  qshap:::qshap_worker_count(2L, 13L, max_core = NA_integer_) == 1L
)
if (isTRUE(parallel::detectCores() >= 2L)) {
  tiny_serial <- rsq(g, X, y, nsample = 2L, ncore = 1L)
  tiny_parallel <- rsq(g, X, y, nsample = 2L, ncore = 4L)
  stopifnot(isTRUE(all.equal(tiny_parallel, tiny_serial, tolerance = 1e-10)))
  for (local in c(FALSE, TRUE)) {
    for (sd_out in c(FALSE, TRUE)) {
      serial <- rsq(g, X, y, nsample = 13L, random_state = 73L,
                    local = local, sd_out = sd_out, ncore = 1L)
      parallel_result <- rsq(g, X, y, nsample = 13L, random_state = 73L,
                             local = local, sd_out = sd_out, ncore = 2L)
      stopifnot(isTRUE(all.equal(parallel_result, serial, tolerance = 1e-10)))
    }
  }
}


# Use a non-CatBoost model to exercise the global PSOCK aggregation. The first
# chunk is constant, the second varies, and all rows fall into the same leaf.
local({
  train <- cbind(signal = rep(c(-1, 1), 16L), unused = 0)
  booster <- xgboost::xgb.train(
    list(objective = "reg:squarederror", max_depth = 1L, eta = 1, lambda = 0,
         base_score = 0, nthread = 1L),
    xgboost::xgb.DMatrix(train, label = train[, "signal"]), nrounds = 1L, verbose = 0L
  )
  delta <- c(0, 0, 0, 0, 2, 2, 3)
  rows <- train[rep(2L, length(delta)), , drop = FALSE]
  incoming <- predict(booster, rows, predcontrib = TRUE)[1L, 1:2]
  expected <- 2 * abs(incoming) * sqrt(length(delta)) * sd(delta) / sum((delta - mean(delta))^2)
  cores <- if (isTRUE(parallel::detectCores() >= 2L)) 1:2 else 1L
  for (workers in cores) {
    for (local_rows in c(FALSE, TRUE)) {
      out <- rsq(gazer(booster), rows, 1e9 + delta, ncore = workers, local = local_rows)
      stopifnot(max(abs(out$sd_rsq - expected)) < 1e-12)
    }
  }
})
