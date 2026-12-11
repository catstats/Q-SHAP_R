#' Summarize the nodes of a fitted tree
#'
#' @param object A simple tree returned by \code{get_tree()}.
#' @param ... Additional arguments (currently unused).
#' @return A data frame with one row per node. Node and feature indices are
#'   zero-based. Leaves have missing child indices and split fields.
#'   \code{cover} is the stored node weight, which can depend on the backend.
#' @keywords internal
#' @export
summary.simple_tree <- function(object, ...) {
  validate_simple_tree(object)
  is_split <- object$children_left >= 0L
  data.frame(
    node = seq_len(object$node_count) - 1L,
    left = ifelse(is_split, object$children_left, NA_integer_),
    right = ifelse(is_split, object$children_right, NA_integer_),
    feature = ifelse(is_split, object$feature, NA_integer_),
    threshold = ifelse(is_split, object$threshold, NA_real_),
    default_left = ifelse(is_split, object$default_left, NA),
    cover = object$n_node_samples,
    value = object$value
  )
}
