#' @import Rcpp
#' @importFrom methods new
#' @importFrom parallel makeCluster stopCluster detectCores
#' @importFrom parallel clusterEvalQ clusterExport parLapply
#' @useDynLib qshap, .registration = TRUE
NULL

#' Create a Q-SHAP tree explainer
#' 
#' Creates an explainer object for computing feature-specific Shapley values
#' from a trained tree ensemble model. Supports XGBoost, LightGBM, and
#' CatBoost models. XGBoost and LightGBM trees must use numeric threshold
#' splits. Categorical columns are allowed when the trees use only numeric splits.
#' Use squared-error regression with XGBoost (\code{reg:squarederror}),
#' LightGBM (\code{regression} or an L2 alias), or CatBoost (\code{RMSE}).
#' 
#' @param model A model object of class \code{xgboost} or \code{xgb.Booster} from \pkg{xgboost}, class \code{lgb.Booster} from \pkg{lightgbm}, or class \code{catboost.Model} from \pkg{catboost}
#' @param max_depth Maximum depth of trees, extracted from \code{model} by default.
#' @param base_score Base score for predictions, extracted from \code{model} by default.
#' @param ... Additional arguments, for future use
#' 
#' @return A \code{qshap_tree_explainer} containing the model information and
#'   preprocessed tree structures. All supported backends share this class;
#'   the \code{model_type} field records the backend for internal dispatch.
#'   
#' @examples
#' library(xgboost)
#' set.seed(42)
#' n <- 100
#' p <- 100
#' X <- matrix(rnorm(n * p), nrow = n, ncol = p)
#' y <- X[, 1] - X[, 2] + rnorm(n, sd = 0.2)
#' model <- xgboost(X, y, nrounds = 15, max_depth = 2, verbosity = 0, nthread = 1)
#' explainer <- gazer(model)
#'
#' @export
gazer <- function(model, max_depth = NULL, base_score = NULL, ...) {
  if (!is.null(max_depth) && (!is_integer_value(max_depth) || max_depth < 1L)) {
    stop("max_depth must be a positive integer", call. = FALSE)
  }
  if (!is.null(base_score) &&
      (!is.numeric(base_score) || is.complex(base_score) ||
       length(base_score) != 1L || !is.finite(base_score))) {
    stop("base_score must be a finite numeric scalar", call. = FALSE)
  }
  UseMethod("gazer")
}

cache_tree_summaries <- function(explainer) {
  explainer$tree_summaries <- lapply(explainer$trees, summarize_tree)
  explainer
}

#' @export
gazer.xgb.Booster <- function(model, ...) {


  model_json <- xgb_read_model(model)
  if (!identical(model_json$learner$objective$name, "reg:squarederror")) {
    stop("qshap requires XGBoost objective='reg:squarederror'.", call. = FALSE)
  }

  # For version 3.1.3.1 and later, we can get max_depth from attributes
  max_depth <- if (!is.null(attributes(model)$params$max_depth)) attributes(model)$params$max_depth else 6

  # Extract base_score - handle various JSON formats
  base_score_raw <- model_json$learner$learner_model_param$base_score
  if (is.character(base_score_raw)) {
    # Handle string format like "[-7.70459E-2]" or just a number string
    base_score_raw <- gsub("\\[|\\]", "", base_score_raw)  # Remove brackets
    base_score <- as.numeric(base_score_raw)
  } else if (is.list(base_score_raw)) {
    base_score <- as.numeric(base_score_raw[[1]])
  } else {
    base_score <- as.numeric(base_score_raw)
  }
  # Fallback to mean of predictions if still NA
  if (is.na(base_score)) {
    warning("Could not extract base_score from model, using 0.5 as default")
    base_score <- 0.5
  }

  # eta: try params first, else JSON
  # eta <- model$params$eta
  # if (is.null(eta)) {
  #   # common JSON locations depending on xgboost build
  #   eta <- model_json$learner$gradient_booster$gbtree_train_param$learning_rate
  #   if (is.null(eta)) eta <- model_json$learner$gradient_booster$gbtree_train_param$eta
  # }
  # if (is.null(eta)) eta <- 0.3
  # eta <- as.numeric(eta)

  xgb_trees <- xgb_formatter(model_json, max_depth)

  explainer <- new_qshap_tree_explainer(
    model = model,
    model_type = "xgboost",
    max_depth = max_depth,
    base_score = base_score,
    trees = xgb_trees,
    store_v_invc = store_complex_v_invc(max_depth * 2),
    store_z = store_complex_root(max_depth * 2)
  )
  explainer$xgb_round_ptr <- xgb_round_boundaries(model, length(xgb_trees), model_json)
  explainer$xgb_numeric_splits_checked <- TRUE

  model_feature_count <- as.integer(model_json$learner$learner_model_param$num_feature)
  if (length(model_feature_count) == 1L && !is.na(model_feature_count)) {
    explainer$n_features <- model_feature_count
    model_feature_names <- unlist(model_json$learner$feature_names, use.names = FALSE)
    if (has_training_feature_names(model_feature_names, model_feature_count)) {
      explainer$training_feature_names <- model_feature_names
    }
  }
  explainer <- cache_tree_summaries(explainer)
  
  validate_qshap_tree_explainer(explainer)
  explainer
}

#' @export
gazer.lgb.Booster <- function(model, max_depth = NULL, ...) {
  # Get max_depth from model parameters or use default
  max_depth <- if (!is.null(model$params$max_depth)) model$params$max_depth else 31
  
  # Format LightGBM trees
  lgb_trees <- lgb_formatter(model, max_depth)

  explainer <- new_qshap_tree_explainer(
    model = model,
    model_type = "lightgbm",
    max_depth = max_depth,
    base_score = NULL,
    trees = lgb_trees,
    store_v_invc = store_complex_v_invc(max_depth * 2),
    store_z = store_complex_root(max_depth * 2)
  )
  explainer$training_feature_names <- attr(lgb_trees, "training_feature_names")

  explainer <- cache_tree_summaries(explainer)
  
  validate_qshap_tree_explainer(explainer)
  explainer
}

#' @export
gazer.catboost.Model <- function(model, max_depth = NULL, ...) {
  # Format CatBoost trees (returns list with metadata attributes)
  cb_trees <- catboost_formatter(model, max_depth)

  # Extract metadata set by formatter
  bias <- attr(cb_trees, "bias")
  if (is.null(bias)) bias <- 0.0
  actual_max_depth <- attr(cb_trees, "max_depth")
  if (is.null(actual_max_depth)) actual_max_depth <- 6L

  if (is.null(max_depth)) {
    max_depth <- actual_max_depth
  } else {
    if (length(max_depth) != 1L || is.na(max_depth) || !is.finite(max_depth) ||
        max_depth < 1 || max_depth != floor(max_depth)) {
      stop("max_depth must be a positive integer.", call. = FALSE)
    }
    # The parsed model gives the exact required depth.  Smaller hints are not
    # safe, while larger hints only inflate the O(depth^2) root caches and can
    # overflow integer dimensions without changing the result.
    max_depth <- actual_max_depth
  }

  explainer <- new_qshap_tree_explainer(
    model = model,
    model_type = "catboost",
    max_depth = max_depth,
    base_score = bias,
    trees = cb_trees,
    store_v_invc = store_complex_v_invc(max_depth * 2),
    store_z = store_complex_root(max_depth * 2)
  )
  explainer$training_feature_names <- attr(cb_trees, "training_feature_names")

  explainer <- cache_tree_summaries(explainer)

  validate_qshap_tree_explainer(explainer)
  explainer
}

# #' @export
# gazer.gbm <- function(model, max_depth = NULL, ...) {
# }

#' @export
gazer.default <- function(model, ...) {
  stop("gazer() expects a fitted xgb.Booster, lgb.Booster, or catboost.Model. Received ",
       paste(class(model), collapse = "/"), call. = FALSE)
}

#' Calculate Q-SHAP loss contributions
#' 
#' Computes the feature-specific loss contributions using Q-SHAP decomposition.
#' This is an internal function typically called by \code{rsq()}.
#' 
#' @param explainer A qshap_tree_explainer object created by \code{gazer()}
#' @param x Feature matrix or data frame
#' @param y Response vector
#' @param y_mean_ori Optional pre-computed mean of y (for efficiency)
#' 
#' @return A matrix of loss contributions with dimensions (n_samples, n_features)
#' 
#' @keywords internal
qshap_loss <- function(explainer, x, y, y_mean_ori = NULL) {
  UseMethod("qshap_loss")
}

#' @export
qshap_loss.qshap_tree_explainer <- function(explainer, x, y, y_mean_ori = NULL) {
  switch(explainer$model_type,
    "xgboost" = qshap_loss_xgboost(explainer, x, y, y_mean_ori),
    "lightgbm" = qshap_loss_lightgbm(explainer, x, y, y_mean_ori),
    "catboost" = qshap_loss_catboost(explainer, x, y, y_mean_ori),
    # "gbm" = qshap_loss_gbm(explainer, x, y, y_mean_ori, progress_bar),
    stop("Unknown model type: ", explainer$model_type)
  )
}

 #' Calculate feature-specific R-squared values
 #' 
 #' Computes feature-specific R-squared values using Q-SHAP decomposition.
 #' Supports parallel processing and sampling for large datasets.
 #' 
 #' @param explainer A qshap_tree_explainer object created by \code{gazer()}
 #' @param x Feature matrix or data frame with n samples and p features
 #' @param y Response vector of length n. The selected rows must have a finite,
 #'   positive total sum of squares about their mean.
 #' @param local Logical; if TRUE, also returns the raw observation-level
 #'   squared-loss contributions in \code{loss} and their normalized
 #'   contributions to the global R-squared decomposition in
 #'   \code{local_rsq}.
 #' @param sd_out Logical; if TRUE, returns standard deviations of R-squared estimates
 #' @param nsample Optional integer from 2 to one less than the number of rows.
 #'   Takes precedence over \code{nfrac}.
 #' @param nfrac Optional fraction strictly between 0 and 1. The number of
 #'   selected rows is rounded down and must be at least two.
 #' @param random_state Integer seed for reproducible sampling
 #' @param ncore Number of cores for parallel processing. Use -1 for all available cores, 
 #'   or a positive integer. At most one worker is used per selected row.
 #'   Default is 1 (no parallelization).
 #' 
 #' @return An unclassed list containing the feature-specific
 #'   R-squared vector in \code{rsq} and, when requested, \code{sd_rsq}. If
 #'   \code{local=TRUE}, the object also contains \code{loss} and
 #'   \code{local_rsq}.
 #'   The \code{loss} matrix is the unchanged raw observation-level Shapley
 #'   decomposition of the change in squared loss. If
 #'   \eqn{Q_\emptyset = \sum_i (y_i - \bar y)^2}, then
 #'   \code{local_rsq = -loss / Q_emptyset}. Thus, \code{local_rsq} contains
 #'   observation-level contributions to the global R-squared decomposition;
 #'   it is not an observation-specific coefficient of determination.
 #'   
 #' @examples
 #' library(xgboost)
 #' set.seed(42)
 #' n <- 100
 #' p <- 100
 #' X <- matrix(rnorm(n * p), nrow = n, ncol = p)
 #' y <- X[, 1] - X[, 2] + rnorm(n, sd = 0.2)
 #' model <- xgboost(X, y, nrounds = 15, max_depth = 2, verbosity = 0, nthread = 1)
 #' explainer <- gazer(model)
 #' phi_rsq <- qshap(explainer, X, y)
 #' print(phi_rsq)
 #'
 #' @keywords internal
qshap_rsq <- function(explainer, x, y, local = FALSE, nsample = NULL, sd_out = TRUE,
                      nfrac = NULL, random_state = 42,
                      ncore = 1L) {
  data <- prepare_qshap_data(explainer, x, y)
  x <- data$x
  y <- data$y
  if (!is_logical_value(local)) {
    stop("local must be TRUE or FALSE", call. = FALSE)
  }
  if (!is_logical_value(sd_out)) {
    stop("sd_out must be TRUE or FALSE", call. = FALSE)
  }
  if (!is_integer_value(ncore) || (ncore != -1L && ncore < 1L)) {
    stop("ncore must be a positive integer or -1", call. = FALSE)
  }
  n <- nrow(x)

  if (!is.null(nsample)) {
    if (!is_integer_value(nsample) || nsample < 2L || nsample >= n) {
      stop("nsample must be an integer from 2 to one less than the number of rows.", call. = FALSE)
    }
  } else if (!is.null(nfrac)) {
    if (!is.numeric(nfrac) || is.complex(nfrac) || length(nfrac) != 1L || !is.finite(nfrac) ||
        nfrac <= 0 || nfrac >= 1) {
      stop("nfrac must be a number strictly between 0 and 1.", call. = FALSE)
    }
    nsample <- floor(n * nfrac)
    if (nsample < 2L) {
      stop("nfrac must select at least two rows.", call. = FALSE)
    }
  }

  if (!is.null(nsample)) {
    if (!is_integer_value(random_state)) {
      stop("random_state must be an integer seed", call. = FALSE)
    }
    set.seed(random_state)
    sample_idx <- sample.int(n, nsample, replace = FALSE)
    x <- x[sample_idx, , drop = FALSE]
    y <- y[sample_idx]
  }
  if (length(y) < 2L) {
    stop("R-squared requires at least two rows.", call. = FALSE)
  }
  y_mean_ori <- mean(y)
  sst <- qshap_response_sst(y)
  if (!is.finite(sst)) {
    stop("R-squared requires a finite total sum of squares for y.", call. = FALSE)
  }
  if (sst == 0) {
    stop("Cannot compute R2 decomposition when y has zero variance.", call. = FALSE)
  }

  result <- qshap_rsq_on_sample(explainer, x, y, y_mean_ori, sst, local, sd_out, ncore)
  result$n_samples <- nrow(x)
  result
}

qshap_rsq_on_sample <- function(explainer, x, y, y_mean_ori, sst, local, sd_out, ncore) {
  if (identical(explainer$model_type, "catboost") && !isTRUE(local)) {
    fast_stats <- qshap_catboost_fast_global_stats(explainer, x, y, compute_sd = sd_out)
    return(list(rsq = fast_stats$rsq, sd_rsq = fast_stats$sd_rsq))
  }

  n <- nrow(x)
  ncore <- qshap_worker_count(ncore, n)

  if (ncore == 1L) {
    loss <- qshap_loss(explainer, x, y, y_mean_ori)
  } else {
    chunks <- qshap_parallel_loss_chunks(explainer, x, y, y_mean_ori, local, sd_out, ncore)
    if (local) loss <- do.call(rbind, chunks)
  }

  # Global-only workers return column sums instead of sending full matrices.
  if (ncore > 1L && !local) {
    loss_sum <- Reduce(`+`, lapply(chunks, `[[`, "sum"))
    if (sd_out) {
      # Combine within-chunk and between-chunk variation in the same coordinates.
      origin <- chunks[[1L]]$origin
      centers <- lapply(chunks, function(x) (x$origin - origin) + x$offset)
      center <- Reduce(`+`, Map(function(x, mu) x$n * mu, chunks, centers)) / n
      m2 <- Reduce(`+`, Map(function(x, mu) x$m2 + x$n * (mu - center)^2,
                            chunks, centers))
    }
  } else {
    loss_sum <- colSums(loss)
    if (sd_out) m2 <- qshap_loss_moments(loss)$m2
  }

  rsq <- -loss_sum / sst
  sd_rsq <- NULL
  if (sd_out) {
    sd_rsq <- sqrt((n / (n - 1L)) * m2) / sst
  }
  if (local) {
    return(list(rsq = rsq, loss = loss, local_rsq = -loss / sst, sd_rsq = sd_rsq))
  }
  list(rsq = rsq, sd_rsq = sd_rsq)
}

qshap_worker_count <- function(ncore, n, max_core = parallel::detectCores(logical = TRUE)) {
  if (is.null(ncore) || length(ncore) != 1L || is.na(ncore)) ncore <- 1L
  ncore <- as.integer(ncore)
  if (is.na(max_core) || max_core < 1L) max_core <- 1L
  if (ncore == -1L) ncore <- max_core
  max(1L, min(ncore, n, max_core))
}

qshap_parallel_loss_chunks <- function(explainer, x, y, y_mean_ori, local, sd_out, ncore) {
  n <- nrow(x)
  # Divide indices into ncore chunks (preserve order)
  idx_chunks <- split(seq_len(n), cut(seq_len(n), breaks = ncore, labels = FALSE))

  # Parallel compute using PSOCK cluster (CRAN/Windows friendly)
  cl <- parallel::makeCluster(ncore)
  on.exit(parallel::stopCluster(cl), add = TRUE)

  # Ensure workers load qshap from the same library paths as the main session.
  # This matters after local/GitHub installs: otherwise PSOCK workers can pick
  # up an older qshap without newer backends such as CatBoost.
  qshap_lib_paths <- .libPaths()
  parallel::clusterExport(cl, varlist = "qshap_lib_paths", envir = environment())
  parallel::clusterEvalQ(cl, {
    .libPaths(qshap_lib_paths)
    suppressPackageStartupMessages(library(qshap))
    NULL
  })

  if (identical(explainer$model_type, "catboost")) {
    worker_has_catboost <- parallel::clusterEvalQ(
      cl,
      exists("qshap_loss_catboost", envir = asNamespace("qshap"), inherits = FALSE)
    )
    if (!all(unlist(worker_has_catboost))) {
      worker_versions <- parallel::clusterEvalQ(cl, as.character(utils::packageVersion("qshap")))
      stop(
        "Parallel CatBoost Q-SHAP requires workers to load a CatBoost-enabled qshap. ",
        "The workers loaded qshap version(s): ",
        paste(unique(unlist(worker_versions)), collapse = ", "),
        ". Reinstall qshap, restart R, and retry. For development sessions, use ",
        "devtools::install() rather than only source()/load_all() before ncore > 1.",
        call. = FALSE
      )
    }
  }

  parallel::parLapply(
    cl, idx_chunks, qshap_loss_chunk, explainer = explainer, features = x, y = y,
    y_mean_ori = y_mean_ori, local = local, sd_out = sd_out
  )
}

qshap_response_sst <- function(y) {
  shifted <- y - as.double(y[1L])
  sum((shifted - mean(shifted))^2)
}

# Center each column relative to its first loss so a large common offset
# does not erase variation between observations.
qshap_loss_moments <- function(loss) {
  origin <- loss[1L, ]
  offset <- m2 <- stats::setNames(numeric(ncol(loss)), colnames(loss))
  for (j in seq_len(ncol(loss))) {
    shifted <- loss[, j] - origin[j]
    offset[j] <- mean(shifted)
    m2[j] <- sum((shifted - offset[j])^2)
  }
  list(n = nrow(loss), origin = origin, offset = offset, m2 = m2)
}

# With static scheduling, each worker receives one chunk and its arguments.
qshap_loss_chunk <- function(idx, explainer, features, y, y_mean_ori, local, sd_out) {
  chunk_loss <- qshap_loss(explainer, features[idx, , drop = FALSE], y[idx], y_mean_ori)
  if (local) return(chunk_loss)
  result <- list(sum = colSums(chunk_loss))
  if (sd_out) result <- c(result, qshap_loss_moments(chunk_loss))
  result
}

#' Calculate feature-specific R-squared values
#'
#' Computes feature-specific R-squared values using Q-SHAP decomposition,
#' returning a \code{qshap_result} object with better formatting and additional metadata.
#' The \code{qshap_result} object includes feature names, total R², sample counts,
#' and provides enhanced \code{print()}, \code{summary()}, and \code{as.data.frame()}
#' methods for easier analysis.
#' Results have the single class \code{qshap_result}, which supplies print,
#' summary, data-frame, plotting, and local-contribution methods. Use \code{local_rsq()}
#' to extract labeled observation-level contributions when \code{local = TRUE}.
#' Use \code{\link{feature_rsq}} for the named global contribution vector.
#'
#' @inheritParams qshap_rsq
#' @param feature_names Character vector of feature names. If NULL, uses column names from x.
#' @return A \code{qshap_result} object containing:
#'   \itemize{
#'     \item \code{rsq}: Numeric vector of feature-specific R² values
#'     \item \code{feature_names}: Character vector of feature names
#'     \item \code{total_rsq}: Total R² (sum of feature-specific values)
#'     \item \code{n_samples}: Number of rows used after any sampling
#'     \item \code{n_features}: Number of features
#'     \item \code{loss}: Unchanged raw observation-level contributions to the
#'       change in squared loss (if \code{local=TRUE})
#'     \item \code{local_rsq}: Observation-level contributions to the global
#'       R-squared decomposition, equal to \code{-loss / Q_emptyset}, where
#'       \eqn{Q_\emptyset = \sum_i (y_i - \bar y)^2}. Its column sums equal
#'       \code{rsq} up to numerical tolerance (if \code{local=TRUE})
#'   }
#'
#' @details
#' The \code{local_rsq} matrix contains local contributions on the R-squared
#' scale. It decomposes each global feature-specific \code{rsq} value across
#' observations and must not be interpreted as an observation-specific
#' coefficient of determination.
#'
#' This function provides a user-friendly interface for Q-SHAP R² computation:
#' \itemize{
#'   \item Automatically extracts feature names from the input data
#'   \item Returns a structured object with metadata
#'   \item Provides enhanced printing with top features displayed by default
#'   \item Includes a comprehensive \code{summary()} method
#'   \item Can be easily converted to a data frame with \code{as.data.frame()}
#' }
#'
#' @examples
#' library(xgboost)
#' set.seed(42)
#' n <- 100
#' p <- 100
#' X <- matrix(rnorm(n * p), nrow = n, ncol = p)
#' y <- X[, 1] - X[, 2] + rnorm(n, sd = 0.2)
#' model <- xgboost(X, y, nrounds = 15, max_depth = 2, verbosity = 0, nthread = 1)
#' explainer <- gazer(model)
#' result <- rsq(explainer, X, y)
#' print(result)
#'
#' @seealso \code{\link{qshap_result}}
#' @export
rsq <- function(explainer, x, y, feature_names = NULL, local = FALSE, nsample = NULL,
                sd_out = TRUE, nfrac = NULL,
                random_state = 42, ncore = 1L) {
  
  if (!is.null(feature_names) &&
      (!is.character(feature_names) || anyNA(feature_names) ||
       !identical(length(feature_names), ncol(x)))) {
    stop("feature_names must contain one nonmissing character label per column of x", call. = FALSE)
  }
  result <- qshap_rsq(
    explainer = explainer,
    x = x,
    y = y,
    local = local,
    nsample = nsample,
    sd_out = sd_out,
    nfrac = nfrac,
    random_state = random_state,
    ncore = ncore
  )

  # Extract feature names
  if (is.null(feature_names)) {
    feature_names <- colnames(x)
    if (is.null(feature_names)) {
      feature_names <- paste0("Feature_", seq_len(ncol(x)))
    }
  }

  # Add names to rsq vector
  names(result$rsq) <- feature_names

  # Add metadata to the unclassed numerical result before assigning its class.
  result$feature_names <- feature_names
  result$total_rsq <- sum(result$rsq, na.rm = TRUE)
  result$n_features <- length(result$rsq)

  # Ensure local matrices are present only when local=TRUE.
  if (!isTRUE(local) && !is.null(result$loss)) {
    result$loss <- NULL
  }
  if (!isTRUE(local) && !is.null(result$local_rsq)) {
    result$local_rsq <- NULL
  }

  class(result) <- "qshap_result"
  return(result)
}

#' Alias for the feature decomposition
#'
#' This is a convenience alias for \code{rsq()} that provides a shorter
#' function name for calculating feature-specific R-squared values.
#'
#' @inheritParams rsq
#' @return A \code{qshap_result} object; see \code{\link{rsq}} for details.
#'
#' @examples
#' library(xgboost)
#' set.seed(42)
#' n <- 100
#' p <- 100
#' X <- matrix(rnorm(n * p), nrow = n, ncol = p)
#' y <- X[, 1] - X[, 2] + rnorm(n, sd = 0.2)
#' model <- xgboost(X, y, nrounds = 15, max_depth = 2, verbosity = 0, nthread = 1)
#' explainer <- gazer(model)
#' phi_rsq <- qshap(explainer, X, y)
#' print(phi_rsq)
#'
#' @seealso \code{\link{rsq}}
#' @export
qshap <- function(explainer, x, y, feature_names = NULL, local = FALSE,
                  nsample = NULL, sd_out = TRUE,
                  nfrac = NULL, random_state = 42, ncore = 1L) {
  rsq(explainer, x, y, feature_names = feature_names, local = local,
      nsample = nsample, sd_out = sd_out,
      nfrac = nfrac, random_state = random_state, ncore = ncore)
}

#' Calculate observation-level loss contributions
#'
#' This is a convenience alias for \code{qshap_loss()} that provides a shorter
#' function name for calculating feature-specific loss contributions.
#'
#' @inheritParams qshap_loss
#' @return A matrix of loss contributions with dimensions (n_samples, n_features)
#'
#' @examples
#' library(xgboost)
#' set.seed(42)
#' n <- 100
#' p <- 100
#' X <- matrix(rnorm(n * p), nrow = n, ncol = p)
#' y <- X[, 1] - X[, 2] + rnorm(n, sd = 0.2)
#' model <- xgboost(X, y, nrounds = 15, max_depth = 2, verbosity = 0, nthread = 1)
#' explainer <- gazer(model)
#' loss_matrix <- loss(explainer, X, y)
#' dim(loss_matrix)
#'
#' @seealso \code{\link{qshap_loss}}
#' @export
loss <- function(explainer, x, y, y_mean_ori = NULL) {
  data <- prepare_qshap_data(explainer, x, y)
  if (!is.null(y_mean_ori) &&
      (!is.numeric(y_mean_ori) || is.complex(y_mean_ori) ||
       length(y_mean_ori) != 1L || !is.finite(y_mean_ori))) {
    stop("y_mean_ori must be a finite numeric scalar", call. = FALSE)
  }
  qshap_loss(explainer, data$x, data$y, y_mean_ori)
}
