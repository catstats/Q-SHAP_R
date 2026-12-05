#' @importFrom xgboost xgb.model.dt.tree
#' @importFrom stats predict
NULL

xgb_categorical_error <- "Q-SHAP does not support XGBoost categorical splits"

xgb_read_model <- function(model) {
  text <- if (inherits(model, "xgb.Booster")) {
    rawToChar(xgboost::xgb.save.raw(model, raw_format = "json"))
  } else {
    paste(readLines(model, warn = FALSE), collapse = "\n")
  }
  tryCatch(jsonlite::fromJSON(text, simplifyVector = FALSE), error = function(e) {
    # Some native exports put bare NaN in the unused numeric threshold. Their
    # nonempty categories_nodes array identifies a fitted categorical split.
    if (grepl('"categories_nodes"\\s*:\\s*\\[\\s*[0-9]', text, perl = TRUE)) {
      stop(xgb_categorical_error, call. = FALSE)
    }
    stop(e)
  })
}

xgb_tree_layout <- function(model_json) {
  gb <- model_json$learner$gradient_booster
  if (is.null(gb)) stop("JSON missing learner$gradient_booster")
  layout <- gb$model
  if (is.null(layout$trees)) layout <- gb$gbtree_model
  if (is.null(layout$trees)) stop("Could not find trees in XGBoost model JSON")
  layout
}

xgb_check_numeric_split_types <- function(tree) {
  if (length(tree$categories_nodes) || any(unlist(tree$split_type, use.names = FALSE) != 0L)) {
    stop(xgb_categorical_error, call. = FALSE)
  }
}

xgb_round_boundaries <- function(model, count, model_json = NULL) {
  if (is.null(model_json)) {
    # A saved explainer from before split-type validation may have cached
    # numeric thresholds for a categorical tree. Check its native model.
    model_json <- xgb_read_model(model)
    for (tree in xgb_tree_layout(model_json)$trees) xgb_check_numeric_split_types(tree)
  }
  learner <- model_json$learner
  params <- learner$learner_model_param
  if (any(as.integer(c(params$num_target, params$num_class)) > 1L)) {
    stop("Q-SHAP requires a single-output XGBoost model")
  }
  layout <- xgb_tree_layout(model_json)
  ptr <- as.integer(unlist(layout$iteration_indptr))
  rounds <- length(model)
  if (!length(ptr) && rounds > 0L && count > 0L && count %% rounds == 0L) {
    ptr <- seq.int(0L, count, by = count %/% rounds)
  }
  if (length(ptr) != rounds + 1L || ptr[1L] != 0L ||
      ptr[length(ptr)] != count || any(diff(ptr) <= 0L)) {
    stop("Invalid XGBoost tree boundaries for boosting rounds")
  }
  ptr
}

# Pool leaves across the round so the quadratic term includes cross-tree pairs.
xgb_round_summary <- function(trees) {
  if (length(trees) == 1L) return(trees[[1L]])
  counts <- vapply(trees, `[[`, integer(1L), "node_count")
  roots <- c(0L, cumsum(counts[-length(counts)]))
  combine <- function(field) unlist(lapply(trees, `[[`, field), use.names = FALSE)
  children <- function(field) {
    unlist(Map(function(tree, offset) {
      child <- tree[[field]]
      branch <- child >= 0L
      child[branch] <- child[branch] + offset
      child
    }, trees, roots), use.names = FALSE)
  }
  summary <- tree_summary(
    children_left = children("children_left"), children_right = children("children_right"),
    feature = combine("feature"), feature_uniq = sort(unique(combine("feature_uniq"))),
    threshold = combine("threshold"), max_depth = max(combine("max_depth")),
    sample_weight = combine("sample_weight"), init_prediction = combine("init_prediction"),
    node_count = sum(counts), default_left = combine("default_left"), xgboost_split = TRUE
  )
  summary$roots <- roots
  summary
}

#' @keywords internal
qshap_loss_xgboost <- function(explainer, x, y, y_mean_ori = NULL) {
  model <- explainer$model
  base_score <- explainer$base_score
  summaries <- explainer$tree_summaries
  if (is.null(summaries)) summaries <- lapply(explainer$trees, summarize_tree)
  ptr <- explainer$xgb_round_ptr
  if (is.null(ptr) || !isTRUE(explainer$xgb_numeric_splits_checked)) {
    ptr <- xgb_round_boundaries(model, length(summaries))
  }

  x <- as.matrix(x)
  loss <- matrix(0, nrow = nrow(x), ncol = ncol(x))
  cum_pred <- rep(base_score, nrow(x))
  rounds <- length(ptr) - 1L
  pb <- if (interactive()) progress::progress_bar$new(
    format = "Progress [:bar] :current/:total (:percent)", total = rounds,
    clear = FALSE, width = 60
  ) else NULL

  for (i in seq_len(rounds)) {
    if (!is.null(pb)) pb$tick()
    indices <- seq.int(ptr[i] + 1L, ptr[i + 1L])
    summary <- xgb_round_summary(summaries[indices])
    shap <- stats::predict(model[i], x, predcontrib = TRUE)
    loss <- loss + loss_treeshap(
      x, y - cum_pred, summary, explainer$store_v_invc, explainer$store_z,
      shap[, -ncol(shap), drop = FALSE], 1
    )
    cum_pred <- cum_pred + (rowSums(shap) - base_score)
  }
  loss
}


# Formats an xgboost model into a list of simple_tree objects
# Becareful that this part is different from the Python version, we scale leaf weights here 
#' @keywords internal
xgb_formatter <- function(model_json, max_depth) {
  # model_json can be:
  #  (1) a parsed list from jsonlite::fromJSON(..., simplifyVector = FALSE), or
  #  (2) a filename to a JSON model file, or
  #  (3) an xgb.Booster (we'll save->read automatically)

  if (inherits(model_json, "xgb.Booster") ||
      (is.character(model_json) && length(model_json) == 1L && file.exists(model_json))) {
    model_json <- xgb_read_model(model_json)
  }

  # case (1): parsed json list
  if (!is.list(model_json)) stop("model_json must be xgb.Booster, a parsed JSON list, or a JSON filename.")

  trees_data <- xgb_tree_layout(model_json)$trees
  out <- vector("list", length(trees_data))

  for (i in seq_along(trees_data)) {
    tr <- trees_data[[i]]
    xgb_check_numeric_split_types(tr)

    # base_weights in XGBoost JSON are already the final tree outputs (eta-scaled during training)
    # Do NOT scale again here - the values are ready to use as-is
    base_w <- as.numeric(unlist(tr$base_weights))
    # Preserve XGBoost's raw split thresholds and learned missing directions.
    # The shared traversal applies float32 strict-less routing for these trees.
    threshold <- as.numeric(unlist(tr[["split_conditions"]]))
    default_left_raw <- tr[["default_left"]]
    default_left <- if (is.null(default_left_raw)) {
      rep.int(FALSE, length(threshold))
    } else {
      as.logical(unlist(default_left_raw))
    }

    out[[i]] <- simple_tree(
      children_left  = as.integer(unlist(tr$left_children)),
      children_right = as.integer(unlist(tr$right_children)),
      feature        = as.integer(unlist(tr$split_indices)),
      threshold      = threshold,
      max_depth      = as.integer(max_depth),
      n_node_samples = as.numeric(unlist(tr$sum_hessian)),
      value          = base_w,
      node_count     = as.integer(tr[["tree_param"]][["num_nodes"]]),
      default_left   = default_left,
      xgboost_split  = TRUE
    )
  }

  out
}
