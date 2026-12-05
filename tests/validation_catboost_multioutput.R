if (requireNamespace("catboost", quietly = TRUE)) {
  x <- cbind(a = c(-2, -1, 1, 2), b = c(0, 1, 0, 1))
  y <- cbind(x[, 1L] + x[, 2L], 2 * x[, 1L] - x[, 2L])
  pool <- catboost::catboost.load_pool(x, label = y)
  model <- catboost::catboost.train(
    pool, params = list(loss_function = "MultiRMSE", iterations = 2L, depth = 1L,
                        random_seed = 13L, thread_count = 1L, logging_level = "Silent",
                        allow_writing_files = FALSE)
  )
  pred <- catboost::catboost.predict(model, pool)
  stopifnot(identical(dim(pred), dim(y)), all(is.finite(pred)), any(pred[, 1L] != pred[, 2L]))

  # A valid two-response regression model cannot be flattened into a scalar R².
  error <- tryCatch(qshap::gazer(model), error = identity)
  stopifnot(inherits(error, "error"),
            grepl("Only scalar-output CatBoost models", conditionMessage(error), fixed = TRUE))
}
