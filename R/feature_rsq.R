#' Extract global feature contributions
#'
#' @param x A Q-SHAP result returned by \code{rsq()}.
#' @return A named numeric vector in the result's feature order.
#' @seealso \code{\link{local_rsq}} for the observation-level contributions.
#' @export
feature_rsq <- function(x) {
  if (!inherits(x, "qshap_result")) {
    stop("x must be a Q-SHAP result returned by rsq()", call. = FALSE)
  }
  values <- x[["rsq"]]
  labels <- x[["feature_names"]]
  if (!is.numeric(values) || is.complex(values) || !is.null(dim(values))) {
    stop("The result must contain a numeric feature contribution vector", call. = FALSE)
  }
  if (!is.null(labels)) {
    if (length(labels) != length(values)) {
      stop("Feature labels must match the global contributions", call. = FALSE)
    }
    names(values) <- labels
  }
  values
}
