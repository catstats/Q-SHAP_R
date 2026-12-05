library(qshap)

if (requireNamespace("lightgbm", quietly = TRUE)) {
  n <- 240L
  raw_x1 <- seq(-2, 2, length.out = n)
  missing_idx <- seq_len(60L)
  y <- ifelse(raw_x1 <= 0, -4, 4)

  X <- cbind(
    x1 = raw_x1,
    x2 = sin(seq_len(n))
  )
  X[missing_idx, 1L] <- NA_real_

  data <- lightgbm::lgb.Dataset(data = X, label = y)
  model <- lightgbm::lgb.train(
    params = list(
      objective = "regression",
      max_depth = 2L,
      num_leaves = 4L,
      learning_rate = 0.3,
      min_data_in_leaf = 1L,
      min_data_in_bin = 1L,
      seed = 42L,
      deterministic = TRUE,
      force_col_wise = TRUE,
      num_threads = 1L,
      verbosity = -1L
    ),
    data = data,
    nrounds = 5L
  )

  tree_table <- lightgbm::lgb.model.dt.tree(model)
  learned_default_left <- tree_table[["default_left"]] == "TRUE"
  stopifnot(any(learned_default_left, na.rm = TRUE))

  explainer <- gazer(model)
  stored_default_left <- unlist(
    lapply(explainer[["trees"]], function(tree) tree[["default_left"]]),
    use.names = FALSE
  )
  stopifnot(any(stored_default_left))

  result <- rsq(explainer, X, y, sd_out = FALSE)
  pred <- stats::predict(model, X)
  fitted_rsq <- 1 - sum((y - pred)^2) / sum((y - mean(y))^2)

  stopifnot(abs(sum(result[["rsq"]]) - fitted_rsq) < 1e-8)

  # For a single-feature stump the full loss change belongs to that feature.
  # The native raw prediction and SHAP bias give a per-row oracle for both T2 and loss.
  zero_limit <- readBin(writeBin(1e-35, raw(), size = 4L), "double", n = 1L, size = 4L)
  probe <- cbind(primary = c(0, NA_real_, -zero_limit, zero_limit,
                             -2 * zero_limit, 2 * zero_limit, -4, 1, 4))
  probe_y <- seq_len(nrow(probe))
  near <- function(x, y) max(abs(as.numeric(x) - as.numeric(y))) < 1e-8

  check_stump <- function(values, labels, mode, direction) {
    params <- list(zero_as_missing = mode == "Zero", use_missing = mode != "None")
    train <- lightgbm::lgb.Dataset(
      cbind(primary = rep(values, each = 12L)), label = rep(labels, each = 12L),
      params = params
    )
    model <- lightgbm::lgb.train(
      c(params, list(objective = "regression", learning_rate = 1, max_depth = 1L,
                     num_leaves = 2L, min_data_in_leaf = 1L, min_data_in_bin = 1L,
                     num_threads = 1L, verbosity = -1L)),
      data = train, nrounds = 1L
    )
    root <- jsonlite::fromJSON(model$dump_model(), simplifyVector = FALSE)$tree_info[[1L]]$tree_structure
    stopifnot(identical(root$missing_type, mode), identical(root$default_left, direction))

    f <- as.numeric(predict(model, probe, type = "raw"))
    bias <- predict(model, probe, type = "contrib")[, 2L]
    expected_t2 <- f^2 - bias^2
    expected_loss <- (probe_y - f)^2 - (probe_y - bias)^2
    expected_local <- -expected_loss / sum((probe_y - mean(probe_y))^2)
    explainer <- gazer(model)
    summary <- explainer$tree_summaries[[1L]]
    stopifnot(identical(summary$missing_type[1L], mode))
    for (algorithm in list(qshap:::T2, qshap:::T2_ol2d)) {
      actual_t2 <- algorithm(probe, summary, explainer$store_v_invc, explainer$store_z)
      stopifnot(near(actual_t2, expected_t2))
    }
    result <- rsq(explainer, probe, probe_y, local = TRUE, sd_out = FALSE)
    stopifnot(near(result$loss, expected_loss), near(result$local_rsq, expected_local),
              near(result$rsq, sum(expected_local)))

    if (mode == "Zero") {
      # This model sends zero and NaN opposite the ordinary numeric comparison.
      stopifnot(direction != (0 <= root$threshold),
                f[1L] == f[2L], f[1L] == f[3L], f[1L] == f[4L], f[1L] != f[5L])
      # Old serialized explainers have neither copy of the per-node missing mode.
      explainer$trees[[1L]]$missing_type <- NULL
      explainer$tree_summaries[[1L]]$missing_type <- NULL
      stopifnot(near(rsq(explainer, probe, probe_y, local = TRUE, sd_out = FALSE)$loss, expected_loss))
    } else if (mode == "None") {
      # At this negative threshold NaN routes like zero despite default_left=TRUE.
      stopifnot(root$threshold < 0, f[1L] == f[2L], f[1L] == f[3L], f[1L] != f[5L])
    }
  }

  values <- c(-0.5, 1, 2, 3, 4, 0, NA_real_)
  labels <- c(-3, -3, -3, 8, 8, 8, 8)
  check_stump(values, labels, "Zero", FALSE)
  check_stump(-values, labels, "Zero", TRUE)
  check_stump(values, labels, "NaN", FALSE)
  check_stump(c(-2, -1, 0, 1, 2, NA_real_), c(-3, -3, 8, 8, 8, 8), "None", TRUE)

  # Independent features give empirical partial predictions for each of the four
  # coalitions. The root uses NaN routing and both child splits use None.
  grid <- expand.grid(a = c(-0.5, 1, 2, 3, 4, 0, NA_real_), b = c(-2, -1, 0, 1, 2))
  train_x <- as.matrix(grid[rep(seq_len(nrow(grid)), each = 4L), ])
  train_y <- ifelse(is.na(train_x[, 1L]) | train_x[, 1L] > 2, 20, -2) +
    ifelse(train_x[, 2L] < 0, -4, 2)
  mixed <- lightgbm::lgb.train(
    list(objective = "regression", learning_rate = 1, max_depth = 2L, num_leaves = 4L,
         min_data_in_leaf = 1L, min_data_in_bin = 1L, num_threads = 1L, verbosity = -1L),
    lightgbm::lgb.Dataset(train_x, label = train_y), nrounds = 1L
  )
  g <- gazer(mixed)
  tree <- g$trees[[1L]]
  stopifnot(identical(tree$missing_type[tree$feature >= 0L], c("NaN", "None", "None")))
  # The native tree is valid. If its left child's routing metadata is lost,
  # the parser must identify the affected node and field before scoring.
  native_root <- jsonlite::fromJSON(mixed$dump_model())$tree_info$tree_structure[1L, , drop = FALSE]
  for (field in c("default_left", "missing_type")) {
    incomplete <- native_root
    incomplete$left_child[[field]] <- NULL
    error <- tryCatch(qshap:::lgb_tree_to_simple(incomplete, max_depth = 2L), error = identity)
    stopifnot(inherits(error, "error"), grepl("Node 1 ", conditionMessage(error), fixed = TRUE),
              grepl(field, conditionMessage(error), fixed = TRUE))
  }
  x <- cbind(a = c(NA, 1, 0, 4), b = c(NA, -zero_limit, -2 * zero_limit, 1))
  y <- c(1, 3, -3, 8)
  empty <- mean(predict(mixed, train_x))
  only_a <- vapply(x[, 1L], function(a) mean(predict(mixed, cbind(a = a, b = train_x[, 2L]))),
                   numeric(1L))
  only_b <- vapply(x[, 2L], function(b) mean(predict(mixed, cbind(a = train_x[, 1L], b = b))),
                   numeric(1L))
  full <- predict(mixed, x)
  # Average each feature's loss change over the two possible feature orders.
  loss <- function(prediction) (y - prediction)^2
  expected <- cbind((loss(only_a) - loss(empty) + loss(full) - loss(only_b)) / 2,
                    (loss(only_b) - loss(empty) + loss(full) - loss(only_a)) / 2)
  stopifnot(near(rsq(g, x, y, local = TRUE, sd_out = FALSE)$loss, expected))
}
