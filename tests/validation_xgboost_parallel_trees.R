library(qshap)

# All four coalitions of a balanced two-feature design can be evaluated by
# averaging native predictions over the coordinates omitted from each coalition.
grid <- as.matrix(expand.grid(a = c(-1, 1), b = c(-1, 1)))
train <- grid[rep(seq_len(nrow(grid)), 20L), , drop = FALSE]
dtrain <- xgboost::xgb.DMatrix(train, label = 5 + 3 * train[, 1L] + 2 * train[, 2L])
rows <- rbind(grid, c(NA, 1), c(1, NA))
target <- c(0, 9, -1, 3, 7, 4)
base <- 1.25

for (width in c(1L, 2L)) {
  model <- xgboost::xgb.train(
    params = list(objective = "reg:squarederror", num_parallel_tree = width,
                  max_depth = 1L, eta = 0.4, base_score = base, lambda = 0, nthread = 1L),
    data = dtrain, nrounds = 2L, verbose = 0L
  )
  if (width == 2L) {
    # Native training can produce identical parallel stumps. Assign the second
    # stump to the other balanced feature before reloading the native model.
    path <- tempfile(fileext = ".json")
    xgboost::xgb.save(model, path)
    saved <- jsonlite::read_json(path, simplifyVector = FALSE)
    trees <- saved$learner$gradient_booster$model$trees
    for (j in c(1L, 3L)) {
      trees[[j + 1L]]$split_indices[[1L]] <- 1L - trees[[j]]$split_indices[[1L]]
    }
    saved$learner$gradient_booster$model$trees <- trees
    jsonlite::write_json(saved, path, auto_unbox = TRUE, digits = NA, always_decimal = TRUE)
    model <- xgboost::xgb.load(path)
    unlink(path)
  }
  g <- gazer(model)
  expected <- matrix(0, nrow(rows), 2L)
  residual <- target - base
  for (i in seq_len(length(model))) {
    round_prediction <- function(data) {
      current <- predict(model[seq_len(i)], data, outputmargin = TRUE)
      previous <- if (i == 1L) base else predict(model[seq_len(i - 1L)], data, outputmargin = TRUE)
      as.numeric(current - previous)
    }
    empty <- (residual - mean(round_prediction(grid)))^2
    only <- lapply(1:2, function(column) {
      vapply(seq_len(nrow(rows)), function(j) {
        background <- grid
        background[, column] <- rows[j, column]
        (residual[j] - mean(round_prediction(background)))^2
      }, numeric(1L))
    })
    residual <- residual - round_prediction(rows)
    full <- residual^2
    expected[, 1L] <- expected[, 1L] + (only[[1L]] - empty + full - only[[2L]]) / 2
    expected[, 2L] <- expected[, 2L] + (only[[2L]] - empty + full - only[[1L]]) / 2
  }
  result <- rsq(g, rows, target, local = TRUE, sd_out = FALSE)
  stopifnot(max(abs(result$loss - expected)) < 2e-5,
            max(abs(result$rsq + colSums(expected) / sum((target - mean(target))^2))) < 1e-6)
  if (width == 2L) {
    # An older saved explainer has no round offsets. Changing the order of the
    # two physical trees within a round must preserve its contribution.
    boundaries <- function() qshap:::xgb_round_boundaries(model, length(g$trees), saved)
    saved$learner$gradient_booster$model$iteration_indptr <- NULL
    stopifnot(identical(boundaries(), c(0L, 2L, 4L)))
    saved$learner$gradient_booster$model$iteration_indptr <- c(0L, 4L, 4L)
    invalid <- tryCatch(boundaries(), error = identity)
    stopifnot(inherits(invalid, "error"), grepl("tree boundaries", conditionMessage(invalid)))
    saved$learner$learner_model_param$num_target <- "2"
    invalid <- tryCatch(boundaries(), error = identity)
    stopifnot(inherits(invalid, "error"), grepl("single-output", conditionMessage(invalid)))

    g$xgb_round_ptr <- NULL
    g$tree_summaries <- NULL
    g$trees <- g$trees[c(2L, 1L, 4L, 3L)]
    restored <- rsq(g, rows, target, local = TRUE, sd_out = FALSE)
    stopifnot(max(abs(restored$loss - expected)) < 2e-5)
  }
}
