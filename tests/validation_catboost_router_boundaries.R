library(qshap)

# One centered stump per border. The two features straddle the 8-bit bin limit.
feature_info <- list(
  list(flat_feature_index = 0L, nan_value_treatment = "AsFalse"),
  list(flat_feature_index = 1L, nan_value_treatment = "AsTrue")
)
stumps <- function(feature, count) {
  lapply(seq_len(count), function(border) {
    split <- list(split_type = "FloatFeature", float_feature_index = feature,
                  border = border)
    qshap:::catboost_oblivious_to_simple(
      list(splits = list(split), leaf_values = c(-1, 1), leaf_weights = c(1, 1)),
      float_features = feature_info
    )
  })
}
trees <- c(stumps(0L, 255L), stumps(1L, 256L))
attr(trees, "catboost_feature_default_left") <- c(TRUE, FALSE)
x <- cbind(
  c(NA, 0, 1, 254.5, 255, 255 + 1e-10, 255.5, 300, NA),
  c(NA, 257, 256.5, 256 + 1e-10, 256, 255.5, 255, 1, 0)
)
y <- as.numeric(seq_len(nrow(x)))
stats <- qshap:::qshap_catboost_fast_global_stats(
  list(trees = trees, base_score = 0), x, y, compute_sd = TRUE
)

# Count right branches by hand. Equality (including rounding to float32)
# goes left. Missing values go left in column one and right in column two.
right1 <- c(0, 0, 0, 254, 254, 254, 255, 255, 0)
right2 <- c(256, 256, 256, 255, 255, 255, 254, 0, 0)
pred1 <- 2 * right1 - 255
pred2 <- 2 * right2 - 256
# Each group of stumps uses just one feature, so its loss contribution is
# exactly the change in squared residuals after adding the group's prediction.
loss <- cbind((y - pred1)^2 - y^2, (y - pred1 - pred2)^2 - (y - pred1)^2)
stopifnot(
  all(stats$loss_sum == colSums(loss)),
  all(stats$loss_sumsq == colSums(loss^2)),
  all(stats$rsq == -colSums(loss) / sum((y - mean(y))^2))
)


# Exercise a full 4096-row routing tile and one final row. The two stumps
# explain different columns, so each one's loss follows directly from its
# prediction and the residual left by the preceding stump.
local({
  pair <- list(trees[[1L]], trees[[256L]])
  attr(pair, "catboost_feature_default_left") <- c(TRUE, FALSE)
  pattern <- rbind(c(NA, NA), c(1, 1), c(2, 2), c(-2, 3))
  rows <- rbind(pattern[rep(1:4, 1024L), ], c(2, -2))
  target <- rep_len(c(-3, 2, 0, 5, 1), nrow(rows))
  first <- ifelse(is.na(rows[, 1L]) | rows[, 1L] <= 1, -1, 1)
  second <- ifelse(is.na(rows[, 2L]) | rows[, 2L] > 1, 1, -1)
  expected <- cbind(1 - 2 * first * target, 1 - 2 * second * (target - first))
  sst <- sum((target - mean(target))^2)
  stats <- qshap:::qshap_catboost_fast_global_stats(list(trees = pair, base_score = 0),
                                                    rows, target, compute_sd = TRUE)
  stopifnot(identical(as.integer(stats$n), 4097L), all(stats$loss_sum == colSums(expected)),
            all(stats$loss_sumsq == colSums(expected^2)),
            max(abs(stats$sd_rsq - sqrt(nrow(rows)) * apply(expected, 2, sd) / sst)) < 1e-12)

  # Persisted tree caches must still describe finite splits and positive cover.
  expect_bad_cache <- function(field, value, message) {
    invalid <- pair
    invalid[[1L]][[field]] <- value
    error <- tryCatch(qshap:::qshap_catboost_fast_global_stats(
      list(trees = invalid, base_score = 0), pattern, 1:4), error = identity)
    stopifnot(inherits(error, "error"), grepl(message, conditionMessage(error), fixed = TRUE))
  }
  expect_bad_cache("threshold", c(Inf, 0, 0), "threshold is invalid")
  expect_bad_cache("n_node_samples", c(2, 0, 1), "tree cover or value")
  expect_bad_cache("value", c(0, -1), "complete symmetric numeric tree")
})
