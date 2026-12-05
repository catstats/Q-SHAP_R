if (requireNamespace("catboost", quietly = TRUE)) {
  library(qshap)

  # Load a native CatBoost ensemble with a constant tree followed by one split.
  run_test <- function() {
    path <- tempfile(fileext = ".json")
    on.exit(unlink(path))
    # Retain the CatBoost version's metadata. Training on -1 and +1
    # supplies a single possible split at zero; assign the leaf values by hand.
    train_x <- cbind(primary = c(-1, 1), ignored = c(0, 0))
    fit <- catboost::catboost.train(
      catboost::catboost.load_pool(train_x, c(-1, 1)),
      params = list(iterations = 1, depth = 1, thread_count = 1,
                    logging_level = "Silent", allow_writing_files = FALSE)
    )
    catboost::catboost.save_model(fit, path, file_format = "json")
    model_json <- jsonlite::fromJSON(path, simplifyVector = FALSE)
    stump <- model_json$oblivious_trees[[1L]]
    stump$leaf_values <- list(-1, 1)
    constant <- list(splits = NULL, leaf_values = list(2), leaf_weights = list(2))
    model_json$oblivious_trees <- list(constant, stump)
    model_json$scale_and_bias <- list(1, list(0))
    jsonlite::write_json(model_json, path, auto_unbox = TRUE, digits = NA)
    model <- catboost::catboost.load_model(path, file_format = "json")
    x <- cbind(primary = c(-1, 0, 1, NA), ignored = c(NA, 9, 5, 7))
    y <- c(0, 1, 3, 4)
    prediction <- c(1, 1, 3, 1)
    native <- catboost::catboost.predict(model, catboost::catboost.load_pool(x))
    stopifnot(isTRUE(all.equal(as.numeric(native), prediction)))

    # Only the split tree contributes to the first feature. The constant
    # tree sets its incoming residual to y - 2. Feature two is never used.
    expected_loss <- cbind((y - prediction)^2 - (y - 2)^2, 0)
    expected_local <- -expected_loss / sum((y - mean(y))^2)
    expected_sd <- sqrt(length(y)) * apply(expected_local, 2L, sd)
    explainer <- gazer(model)
    local <- rsq(explainer, x, y, local = TRUE)
    global <- rsq(explainer, x, y)
    stopifnot(
      isTRUE(all.equal(unname(local$loss), unname(expected_loss))),
      isTRUE(all.equal(unname(local$local_rsq), unname(expected_local))),
      isTRUE(all.equal(unname(local$rsq), unname(colSums(expected_local)))),
      isTRUE(all.equal(unname(global$rsq), unname(colSums(expected_local)))),
      isTRUE(all.equal(unname(global$sd_rsq), unname(expected_sd)))
    )
    if (isTRUE(parallel::detectCores() >= 2L)) {
      workers <- rsq(explainer, x, y, local = TRUE, ncore = 2L)
      stopifnot(isTRUE(all.equal(workers, local, tolerance = 1e-12)))
    }

    # Neither constant tree has a split. Scale and bias still set the native
    # prediction, while every feature's loss contribution and SD are zero.
    second <- constant
    second$leaf_values <- list(-0.5)
    model_json$oblivious_trees <- list(constant, second)
    model_json$scale_and_bias <- list(1.5, list(0.25))
    jsonlite::write_json(model_json, path, auto_unbox = TRUE, digits = NA)
    model <- catboost::catboost.load_model(path, file_format = "json")
    native <- catboost::catboost.predict(model, catboost::catboost.load_pool(x))
    stopifnot(all(native == 2.5))
    explainer <- gazer(model)
    local <- rsq(explainer, x, y, local = TRUE)
    global <- rsq(explainer, x, y)
    stopifnot(identical(dim(local$loss), dim(x)), all(local$loss == 0),
              identical(dim(local$local_rsq), dim(x)), all(local$local_rsq == 0),
              identical(unname(local$rsq), c(0, 0)), identical(unname(global$rsq), c(0, 0)),
              identical(unname(local$sd_rsq), c(0, 0)), identical(unname(global$sd_rsq), c(0, 0)))
  }

  run_test()
}
