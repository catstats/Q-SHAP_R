library(qshap)
X <- cbind(a = rep(c(0, 0, 1, 1), 32), b = rep(c(0, 1), 64))
y <- X[, 1L]

expect_rejection <- function(model, expected) {
  force(model)
  err <- tryCatch(gazer(model), error = identity)
  stopifnot(inherits(err, "error"), grepl(expected, conditionMessage(err), fixed = TRUE))
}

if (requireNamespace("xgboost", quietly = TRUE)) {
  data <- xgboost::xgb.DMatrix(X, label = y)
  model <- xgboost::xgb.train(
    params = list(objective = "reg:squarederror", max_depth = 1L, nthread = 1L),
    data = data, nrounds = 4L, verbose = 0L
  )
  result <- rsq(gazer(model), X, y, sd_out = FALSE)
  ref <- 1 - sum((y - predict(model, X))^2) / sum((y - mean(y))^2)
  stopifnot(abs(sum(result$rsq) - ref) < 1e-6)
}

if (requireNamespace("lightgbm", quietly = TRUE)) {
  fit <- function(obj) lightgbm::lgb.train(
    params = list(objective = obj, max_depth = 2L, num_threads = 1L, verbosity = -1L),
    data = lightgbm::lgb.Dataset(X, label = y), nrounds = 2L
  )
  invisible(gazer(fit("l2")))
  expect_rejection(fit("regression_l1"), "objective='regression'")
}

if (requireNamespace("catboost", quietly = TRUE)) {
  model <- catboost::catboost.train(
    catboost::catboost.load_pool(X, label = y),
    params = list(loss_function = "MAE", iterations = 2L, thread_count = 1L,
                  logging_level = "Silent", allow_writing_files = FALSE)
  )
  expect_rejection(model, "loss_function='RMSE'")
}
