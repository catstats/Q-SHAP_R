suppressPackageStartupMessages(library(qshap))

validate_catboost_parser_fastpath <- function(depth = 8L, p = 4L) {
  namespace <- asNamespace("qshap")
  original <- get("catboost_split_info", envir = namespace, inherits = FALSE)
  calls <- 0L
  counted <- function(...) {
    calls <<- calls + 1L
    original(...)
  }
  assignInNamespace("catboost_split_info", counted, ns = "qshap")
  on.exit(
    assignInNamespace("catboost_split_info", original, ns = "qshap"),
    add = TRUE
  )

  splits <- lapply(seq_len(depth), function(level) {
    list(
      split_type = "FloatFeature",
      float_feature_index = as.integer((level - 1L) %% p),
      border = level / 10
    )
  })
  float_features <- lapply(seq_len(p), function(feature) {
    list(
      flat_feature_index = as.integer(feature - 1L),
      nan_value_treatment = "AsFalse"
    )
  })
  num_leaves <- 2^depth
  tree_json <- list(
    splits = splits,
    leaf_values = seq_len(num_leaves) / num_leaves,
    leaf_weights = rep(1, num_leaves)
  )

  converter <- get("catboost_oblivious_to_simple", envir = namespace)
  tree <- converter(tree_json, float_features = float_features)

  stopifnot(calls == depth)
  stopifnot(tree$node_count == 2^(depth + 1L) - 1L)
  for (tree_depth in 0:(depth - 1L)) {
    positions <- seq.int(2^tree_depth, 2^(tree_depth + 1L) - 1L)
    stopifnot(length(unique(tree$feature[positions])) == 1L)
    stopifnot(length(unique(tree$threshold[positions])) == 1L)
  }
}

validate_catboost_parser_fastpath()


local({
  split <- list(split_type = "FloatFeature", float_feature_index = 0L, border = 0.5)
  metadata <- list(list(flat_feature_index = 1L, nan_value_treatment = "AsTrue"))
  symmetric <- list(splits = list(split), leaf_values = c(-2, 4), leaf_weights = c(3, 1))
  general <- list(split = split, left = list(value = -2, weight = 3),
                  right = list(value = 4, weight = 1))
  as_symmetric <- function(tree = symmetric, meta = metadata) {
    qshap:::catboost_oblivious_to_simple(tree, scale = 1.5, float_features = meta)
  }
  as_general <- function(tree = general) {
    qshap:::catboost_general_to_simple(tree, scale = 1.5, float_features = metadata)
  }
  expect_error <- function(expr, message) {
    error <- tryCatch({ force(expr); NULL }, error = identity)
    stopifnot(inherits(error, "error"), grepl(message, conditionMessage(error), fixed = TRUE))
  }
  rows <- data.frame(unused = c(12, -12, 12), signal = c(0.5, 0.75, NA_real_))
  for (tree in list(as_symmetric(), as_general())) {
    trees <- list(tree)
    stopifnot(identical(tree$feature[1L], 1L),
              identical(tree$n_node_samples, c(4, 3, 1)),
              identical(qshap:::catboost_predict_from_trees(rows, trees), c(-3, 6, 6)))
    attr(trees, "bias") <- 0.5
    stopifnot(identical(qshap:::catboost_predict_from_trees(rows, trees), c(-2.5, 6.5, 6.5)))
    expect_error(qshap:::catboost_qshap_matrix(rows, trees), "missing-value metadata")
    expect_error(qshap:::catboost_predict_simple_tree(rows[, 1L, drop = FALSE], tree), "only 1 columns")
    attr(trees, "catboost_feature_default_left") <- c(TRUE, FALSE)
    prepared <- qshap:::catboost_qshap_matrix(rows, trees)
    stopifnot(identical(unname(prepared[, 2L]), c(0.5, 0.75, Inf)))
  }
  ints <- data.frame(a = 1:3, b = 4:6)
  fast <- qshap:::catboost_qshap_matrix(ints, float32 = FALSE)
  stopifnot(is.double(fast), identical(dimnames(fast), dimnames(as.matrix(ints))),
            all(fast == as.matrix(ints)))
  for (round_features in c(TRUE, FALSE)) {
    expect_error(qshap:::catboost_qshap_matrix(data.frame(a = "x"), float32 = round_features),
                 "numeric matrix")
  }

  bad_split <- function(field, value) {
    tree <- symmetric
    tree$splits[[1L]][[field]] <- value
    as_symmetric(tree)
  }
  expect_error(bad_split("split_type", NULL), "missing split_type")
  expect_error(bad_split("float_feature_index", 0.5), "float_feature_index")
  expect_error(bad_split("border", Inf), "border")
  expect_error(bad_split("float_feature_index", 1L), "does not contain it")
  expect_error(as_symmetric(meta = list(list(flat_feature_index = -1L))), "flat feature index")
  expect_error(as_symmetric(meta = list(list(flat_feature_index = 1L, nan_value_treatment = "Unknown"))),
               "nan_value_treatment")
  no_policy <- as_symmetric(meta = list(list(flat_feature_index = 1L)))
  stopifnot(qshap:::catboost_predict_simple_tree(rows, no_policy)[3L] == -3)
  expect_error(as_symmetric(utils::modifyList(symmetric, list(leaf_weights = c(-1, 1)))),
               "leaf values or weights")
  expect_error(as_symmetric(list(leaf_values = c(-2, 4), leaf_weights = c(3, 1))), "expected 1")
  expect_error(as_general(list(split = split, left = general$left)), "missing a child")
  expect_error(as_general(utils::modifyList(general, list(right = "invalid"))), "Invalid CatBoost node")
  expect_error(as_general(list(weight = 1)), "nor a scalar leaf")
  expect_error(as_general(list(value = c(1, 2), weight = 1)), "leaf value")
  expect_error(as_general(list(value = 1, weight = -2)), "leaf weight")
})

message("CatBoost parser validation passed.")
