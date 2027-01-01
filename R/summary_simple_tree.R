#' Summarize the nodes of a fitted tree
#'
#' @param object A simple tree returned by \code{get_tree()}.
#' @param ... Additional arguments (currently unused).
#' @return A data frame with one row per node and one-based node indices.
#'   The feature column shows training feature names when available and
#'   one-based column indices otherwise. Leaves have missing child indices
#'   and split fields.
#'   \code{cover} is the stored node weight, which can depend on the backend.
#' @keywords internal
#' @export
summary.simple_tree <- function(object, ...) {
  validate_simple_tree(object)
  is_split <- object$children_left >= 0L
  feature <- ifelse(is_split, object$feature + 1L, NA_integer_)
  feature_names <- attr(object, "feature_names", exact = TRUE)
  if (has_training_feature_names(feature_names) &&
      all(feature[is_split] <= length(feature_names))) {
    feature <- feature_names[feature]
  }
  data.frame(
    node = seq_len(object$node_count),
    left = ifelse(is_split, object$children_left + 1L, NA_integer_),
    right = ifelse(is_split, object$children_right + 1L, NA_integer_),
    feature = feature,
    threshold = ifelse(is_split, object$threshold, NA_real_),
    default_left = ifelse(is_split, object$default_left, NA),
    cover = object$n_node_samples,
    value = object$value
  )
}
