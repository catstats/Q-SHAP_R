library(qshap)

expect_categorical_error <- function(expr, engine) {
  error <- tryCatch({ force(expr); NULL }, error = identity)
  stopifnot(inherits(error, "error"),
            grepl(paste(engine, "categorical splits"), conditionMessage(error), fixed = TRUE))
}

grid <- as.matrix(expand.grid(group = 0:3, signal = c(-1, 1)))
train <- grid[rep(seq_len(nrow(grid)), 12L), , drop = FALSE]
rows <- cbind(group = c(0, 1, 3, NA, 2), signal = c(-1, 1, 0, 1, NA))
y <- c(-1, 3, 0, 1, 2)

for (engine in c("XGBoost", "LightGBM")) {
  for (split in c("one", "set", "numeric")) {
    high <- switch(split, one = train[, 1] == 1, set = train[, 1] %in% c(0, 2),
                   numeric = train[, 2] > 0)
    target <- ifelse(high, 3, -1)
    onehot <- if (split == "set") 1L else 10L
    if (engine == "XGBoost") {
      dtrain <- xgboost::xgb.DMatrix(train, label = target, feature_types = c("c", "q"))
      model <- xgboost::xgb.train(
        params = list(objective = "reg:squarederror", tree_method = "hist", base_score = 0,
                      max_depth = 1L, eta = 1, lambda = 0, min_child_weight = 0,
                      max_cat_to_onehot = onehot, nthread = 1L),
        data = dtrain, nrounds = 1L, verbose = 0L
      )
      dump <- xgboost::xgb.dump(model, dump_format = "json")
      node <- jsonlite::fromJSON(dump, simplifyVector = FALSE)[[1L]]
      count <- if (is.list(node$split_condition)) length(node$split_condition) else 0L
    } else {
      dtrain <- lightgbm::lgb.Dataset(train, label = target, categorical_feature = "group")
      model <- lightgbm::lgb.train(
        params = list(objective = "regression", max_depth = 1L, num_leaves = 2L,
                      learning_rate = 1, min_data_in_leaf = 1L, min_data_per_group = 1L,
                      cat_smooth = 0, cat_l2 = 0, max_cat_to_onehot = onehot,
                      boost_from_average = FALSE, num_threads = 1L, verbosity = -1L),
        data = dtrain, nrounds = 1L
      )
      node <- jsonlite::fromJSON(model$dump_model(), simplifyVector = FALSE)$tree_info[[1L]]$tree_structure
      count <- if (node$decision_type == "==") length(strsplit(node$threshold, "||", fixed = TRUE)[[1L]]) else 0L
    }
    stopifnot(count == switch(split, one = 1L, set = 2L, numeric = 0L),
              max(abs(predict(model, train) - target)) < 1e-6)
    if (split != "numeric") {
      expect_categorical_error(gazer(model), engine)
      if (engine == "XGBoost") categorical_model <- model
    } else {
      # This model still declares column 1 categorical, but splits only on
      # column 2. The native leaves predict -1 and 3 with equal training cover.
      expected <- (y - predict(model, rows))^2 - (y - 1)^2
      g <- gazer(model)
      local <- rsq(g, rows, y, local = TRUE)
      stopifnot(all(local$loss[, 1L] == 0), max(abs(local$loss[, 2L] - expected)) < 1e-6,
                abs(local$rsq[2L] + sum(expected) / sum((y - mean(y))^2)) < 1e-6)
      if (engine == "XGBoost") {
        # All three inputs to the formatter must describe the same numeric tree.
        path <- tempfile(fileext = ".json")
        xgboost::xgb.save(model, path)
        from_file <- qshap:::xgb_formatter(path, g$max_depth)
        stopifnot(identical(from_file, qshap:::xgb_formatter(model, g$max_depth)),
                  identical(from_file, g$trees))
        xgboost::xgb.save(categorical_model, path)
        expect_categorical_error(qshap:::xgb_formatter(path, 1L), engine)
        unlink(path)
        g$xgb_numeric_splits_checked <- NULL
        stopifnot(isTRUE(all.equal(rsq(g, rows, y, local = TRUE)$loss, local$loss)))
        g$model <- categorical_model
        expect_categorical_error(rsq(g, rows, y, local = TRUE), engine)
      }
    }
  }
}

# Older/alternate exports can have a valid JSON threshold placeholder. Use
# the categorical split metadata even when the JSON parser accepts the model.
tree <- list(split_type = list(1L, 0L, 0L))
layout <- list(learner = list(gradient_booster = list(gbtree_model = list(trees = list(tree)))))
expect_categorical_error(qshap:::xgb_formatter(layout, 1L), "XGBoost")
