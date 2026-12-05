#' @importFrom xgboost xgb.model.dt.tree
#' @importFrom stats predict
NULL


xgb_round_boundaries <- function(model, count, model_json = NULL) {
  if (is.null(model_json)) {
    raw_model <- xgboost::xgb.save.raw(model, raw_format = "json")
    model_json <- jsonlite::fromJSON(rawToChar(raw_model), simplifyVector = FALSE)
  }
  learner <- model_json$learner
  params <- learner$learner_model_param
  if (any(as.integer(c(params$num_target, params$num_class)) > 1L)) {
    stop("Q-SHAP requires a single-output XGBoost model")
  }
  gb <- learner$gradient_booster
  layout <- if (is.null(gb$model)) gb$gbtree_model else gb$model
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
  if (is.null(ptr)) ptr <- xgb_round_boundaries(model, length(summaries))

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

  # case (3): booster
  if (inherits(model_json, "xgb.Booster")) {
    fn <- tempfile(fileext = ".json")
    xgboost::xgb.save(model_json, fn)
    model_json <- jsonlite::fromJSON(fn, simplifyVector = FALSE)
    unlink(fn)
  }

  # case (2): filename
  if (is.character(model_json) && length(model_json) == 1L && file.exists(model_json)) {
    model_json <- jsonlite::fromJSON(model_json, simplifyVector = FALSE)
  }

  # case (1): parsed json list
  if (!is.list(model_json)) stop("model_json must be xgb.Booster, a parsed JSON list, or a JSON filename.")

  # ---- robust tree path (xgboost JSON differs across builds) ----
  gb <- model_json$learner$gradient_booster
  if (is.null(gb)) stop("JSON missing learner$gradient_booster")

  # common locations:
  # A) gb$model$trees
  trees_data <- gb$model$trees

  # B) gb$gbtree_model$trees (seen in many versions)
  if (is.null(trees_data)) trees_data <- gb$gbtree_model$trees

  # C) gb$model$gbtree_model_param + gb$model$trees (rare combos)
  if (is.null(trees_data) && !is.null(gb$model) && !is.null(gb$model$trees)) trees_data <- gb$model$trees

  if (is.null(trees_data)) {
    stop("Could not find trees in JSON. Inspect with names(model_json$learner$gradient_booster).")
  }

  out <- vector("list", length(trees_data))

  for (i in seq_along(trees_data)) {
    tr <- trees_data[[i]]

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
