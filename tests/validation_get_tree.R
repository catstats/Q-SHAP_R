library(qshap)

tree <- qshap:::simple_tree(
  c(1L, -1L, -1L), c(2L, -1L, -1L), c(0L, -1L, -1L),
  c(0.5, 0, 0), 1L, c(10L, 6L, 4L), c(0.1, -0.2, 0.55), 3L
)
explainer <- structure(
  list(trees = list(tree)),
  class = "qshap_tree_explainer"
)

stopifnot(identical(get_tree(explainer), tree), inherits(get_tree(explainer), "simple_tree"))

expect_error <- function(expr, pattern) {
  error <- tryCatch({ force(expr); NULL }, error = identity)
  stopifnot(inherits(error, "error"), grepl(pattern, conditionMessage(error)))
}
expect_error(get_tree(list(trees = list(tree))), "qshap_tree_explainer")
expect_error(get_tree(NULL), "qshap_tree_explainer")
for (index in list(0, -1, 2, Inf, NaN, NA_real_, 1.5, "1", c(1, 1), numeric())) {
  expect_error(get_tree(explainer, index), "one-based tree index")
}
expect_error(get_tree(structure(list(), class = "qshap_tree_explainer")), "list of stored trees")


# get_tree() validates persisted model data before returning it to callers.
local({
  text <- capture.output(returned <- withVisible(print(get_tree(explainer))))
  stopifnot(!returned$visible, identical(returned$value, tree),
            any(grepl("Leaf nodes: 2", text, fixed = TRUE)), any(grepl("Max depth: 1", text)))
  invalid <- function(stored, message) {
    copy <- explainer
    copy$trees <- list(stored)
    expect_error(get_tree(copy), message)
  }
  invalid(unclass(tree), "class 'simple_tree'")
  broken <- tree
  broken$feature <- NULL
  invalid(broken, "feature")
  broken <- tree
  broken$value <- broken$value[-1L]
  invalid(broken, "node vectors")
  broken <- tree
  broken$max_depth <- -1L
  invalid(broken, "max_depth")

  cached <- qshap:::summarize_tree(tree)
  text <- capture.output(returned <- withVisible(print(cached)))
  stopifnot(identical(returned$value, cached), !returned$visible,
            any(grepl("Nodes: 3", text)), any(grepl("Unique features: 1", text)))
  expect_error(qshap:::validate_tree_summary(unclass(cached)), "class 'tree_summary'")
  broken <- cached
  broken$sample_weight <- NULL
  expect_error(qshap:::validate_tree_summary(broken), "sample_weight")
  broken <- cached
  broken$threshold <- broken$threshold[-1L]
  expect_error(qshap:::validate_tree_summary(broken), "node vectors")
})

nodes <- summary(tree)
stopifnot(identical(nodes$node, 1:3), nodes$left[1] == 2L,
          nodes$right[1] == 3L, nodes$feature[1] == 1L,
          all(is.na(nodes$feature[-1])), tree$feature[1] == 0L)

named <- explainer
named$trees[[1L]]$feature[1L] <- 7L
named$training_feature_names <- c(paste0("x", 1:7), "median_income")
named_nodes <- summary(get_tree(named))
stopifnot(
  identical(named_nodes$feature, c("median_income", NA_character_, NA_character_)),
  identical(named$trees[[1L]]$feature[1L], 7L),
  is.null(attr(named$trees[[1L]], "feature_names")),
  identical(summary(named$trees[[1L]])$feature, c(8L, NA_integer_, NA_integer_))
)
