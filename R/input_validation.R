is_integer_value <- function(x) {
  is.numeric(x) && !is.complex(x) && length(x) == 1L && is.finite(x) &&
    abs(x) <= .Machine$integer.max && x == trunc(x)
}

is_logical_value <- function(x) {
  is.logical(x) && length(x) == 1L && !is.na(x)
}

has_training_feature_names <- function(x, n_features = length(x)) {
  is.character(x) && length(x) > 0L && isTRUE(length(x) == n_features) &&
    !anyNA(x) && all(nzchar(x)) && !anyDuplicated(x)
}

prepare_qshap_data <- function(explainer, x, y) {
  validate_qshap_tree_explainer(explainer)
  if (length(dim(x)) != 2L || any(dim(x) == 0L)) {
    stop("x must be a nonempty numeric matrix or data frame", call. = FALSE)
  }
  x <- as.matrix(x)
  if ((!is.numeric(x) && !is.logical(x)) || is.complex(x) || any(is.infinite(x))) {
    stop("x must contain numeric features without infinite values", call. = FALSE)
  }
  if (!is.numeric(y) || is.complex(y) || length(y) != nrow(x) ||
      (length(dim(y)) > 0L && !(is.matrix(y) && ncol(y) == 1L)) ||
      any(!is.finite(y))) {
    stop(
      "y must contain one finite numeric value per row of x (expected ",
      nrow(x), ", got ", length(y), ")",
      call. = FALSE
    )
  }

  required_features <- explainer[["n_features"]]
  if (!is.null(required_features) && ncol(x) != required_features) {
    stop("x has ", ncol(x), " columns, but the fitted model requires ",
         required_features, call. = FALSE)
  }
  if (is.null(required_features)) {
    used <- lapply(explainer$trees, function(tree) tree$feature[tree$children_left >= 0L])
    if (max(c(-1L, unlist(used, use.names = FALSE))) >= ncol(x)) {
      stop("x has too few feature columns for the fitted model's splits", call. = FALSE)
    }
  }
  training_names <- explainer[["training_feature_names"]]
  input_names <- colnames(x)
  # Some CatBoost model dumps omit trailing ignored columns. Only compare
  # complete schemas with the same width as the supplied input.
  if (!is.null(training_names) && length(input_names) == length(training_names)) {
    if (identical(explainer$model_type, "lightgbm")) {
      input_names <- gsub(" ", "_", input_names, fixed = TRUE)
    }
    if (!identical(input_names, training_names)) {
      stop("x column names must match the fitted model's feature names in training order",
           call. = FALSE)
    }
  }

  list(x = x, y = as.numeric(y))
}
