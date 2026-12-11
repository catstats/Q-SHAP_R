<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/qshap-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/qshap-logo.png">
    <img src="docs/figures/qshap-logo.png" width="146" alt="Q-SHAP">
  </picture>
</h1>

<p align="center"><strong>Feature-specific R² for tree ensembles in R</strong></p>

<p align="center">
  <a href="https://cran.r-project.org/package=qshap"><img src="https://www.r-pkg.org/badges/version/qshap" alt="CRAN version"></a>
  <a href="https://cran.r-project.org/package=qshap"><img src="https://cranlogs.r-pkg.org/badges/grand-total/qshap?color=blue" alt="Total CRAN downloads"></a>
  <a href="https://cranlogs.r-pkg.org/downloads/total/last-month/qshap"><img src="https://cranlogs.r-pkg.org/badges/qshap?color=6254bf" alt="CRAN downloads in the past 30 days"></a>
  <a href="https://github.com/catstats/Q-SHAP_R/actions/workflows/rhub.yaml"><img src="https://github.com/catstats/Q-SHAP_R/actions/workflows/rhub.yaml/badge.svg" alt="R-hub checks"></a>
  <a href="https://github.com/catstats/Q-SHAP_R/actions/workflows/coverage.yml"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fcatstats%2FQ-SHAP_R%2Fcoverage-badges%2Fr-badge.json" alt="R line coverage"></a>
  <a href="https://github.com/catstats/Q-SHAP_R/actions/workflows/coverage.yml"><img src="https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fcatstats%2FQ-SHAP_R%2Fcoverage-badges%2Fcpp-badge.json" alt="C++ line coverage"></a>
  <a href="https://www.gnu.org/licenses/old-licenses/gpl-2.0.html"><img src="https://img.shields.io/badge/license-GPL%20v2%2B-6254bf" alt="License: GPL v2 or later"></a>
  <a href="https://cran.r-project.org/web/packages/qshap/refman/qshap.html"><img src="https://img.shields.io/badge/docs-R%20manual-2875cb" alt="R reference manual"></a>
  <a href="https://arxiv.org/abs/2608.24104v2"><img src="https://img.shields.io/badge/arXiv-software%20paper-b02071" alt="Software paper on arXiv"></a>
  <a href="https://doi.org/10.48550/arXiv.2407.03515"><img src="https://img.shields.io/badge/DOI-method%20paper-7341b3" alt="Method paper DOI 10.48550/arXiv.2407.03515"></a>
</p>

<p align="center"><a href="#installation">Install</a> · <a href="#quick-start-with-xgboost">Quick start</a> · <a href="#api-reference">API</a> · <a href="#citation">Cite</a> · <a href="https://github.com/catstats/Q-SHAP">Python package</a></p>

Q-SHAP uses an exact, polynomial-time Shapley decomposition to measure how much each feature contributes to a tree ensemble’s R².

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/california-rsq-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/california-rsq.png">
    <img src="docs/figures/california-rsq.png" width="840" alt="California housing. Model R² is 0.765 for the fitted XGBoost model. Median income contributes 0.466 and ocean proximity contributes 0.115.">
  </picture>
</p>

In the California housing example, median income and ocean proximity together account for **76% of the fitted model’s R²**. [See the case study](https://arxiv.org/html/2608.24104v2)

The R package supports **XGBoost**, **LightGBM**, and **CatBoost** regression models. Explore [plots](#visualization-options), [parallel processing](#parallel-processing), and [sampling for large datasets](#sampling-large-datasets).

## Installation

```r
install.packages("qshap")
library(qshap)
```

<details>
<summary>Install from local source</summary>

From the R package source directory:

```r
install.packages("remotes")
remotes::install_local(".", dependencies = NA, upgrade = "never")
```

Or, from the directory containing the source archive:

```r
remotes::install_local("qshap_3.1.0.tar.gz", dependencies = NA, upgrade = "never")
```

The examples using `summary(tree)` and `feature_rsq(result)` use qshap 3.1.0.

Local source installation requires the R development tools for your platform,
including a C++ compiler.

</details>

## Quick Start with XGBoost

Given a fitted XGBoost regressor `model`, its feature matrix `X`, and observed outcomes `y`, compute and plot the feature contributions.

```r
result <- rsq(gazer(model), X, y)
print(result)
plot(result, label = colnames(X))
```

<details>
<summary>Run the full Boston housing example</summary>

```r
# Load required libraries
library(xgboost)
library(qshap)
library(ggplot2)

# Load the Boston Housing dataset
data(Boston, package = "MASS")

X <- Boston[, -14]  # All columns except medv (target)
y <- Boston$medv


# Train XGBoost model
model <- xgboost(
  x = as.matrix(X),
  y = y,
  nrounds = 50,
  max_depth = 2,
  learning_rate = 0.1,
  objective = "reg:squarederror",
  nthread = 1,
  verbosity = 0
)

# Create Q-SHAP explainer
explainer <- gazer(model)

# Return the first tree already stored by gazer
tree <- get_tree(explainer, 1)
print(tree)
head(summary(tree))

# Calculate feature-specific R^2 values using the rsq() wrapper
# This returns a qshap_result object with enhanced formatting
result <- rsq(explainer, X, y)

# Print shows top 10 features automatically
print(result)

# Save a structured summary and display the top five features
result_summary <- summary(result)
result_summary$total_rsq
result_summary$features
print(result_summary, n = 5)

# Convert to data frame for further analysis
df <- as.data.frame(result)

# Calculate loss contributions directly using loss() alias
loss_matrix <- loss(explainer, X, y)

# Request both local decompositions
local_result <- rsq(explainer, X, y, local = TRUE)
raw_loss <- loss(explainer, X, y)

# Observation-level contributions to the global R² decomposition
local_contributions <- local_rsq(local_result)
stopifnot(isTRUE(all.equal(
  colSums(local_contributions),
  feature_rsq(local_result),
  check.attributes = FALSE
)))

# The heatmap displays local_rsq by default; n_show controls the number of observations
plot(
  local_result,
  type = "heatmap",
  feature_names = colnames(X),
  n_show = 20
)

# Calculate model R^2 for verification
ypred <- predict(model, as.matrix(X))
sst <- sum((y - mean(y))^2)
sse <- sum((y - ypred)^2)
model_rsq <- 1 - sse/sst

print(paste("Total R^2:", round(sum(feature_rsq(result)), 4)))
print(paste("Model R^2:", round(model_rsq, 4)))

# Visualize feature-specific R^2
plot(
  result,
  label = colnames(X),
  rotation = 45,
  color_map_name = "Blues",
  title = "Feature-Specific R² (XGBoost)"
)
```

</details>

## Example with LightGBM

<details>
<summary>Run the LightGBM example</summary>

```r
# Load required libraries
library(lightgbm)
library(qshap)

# Load the same Boston Housing dataset used above
data(Boston, package = "MASS")

X <- as.matrix(Boston[, -14])  # All columns except medv (target)
y <- Boston$medv

# Create LightGBM dataset
dtrain <- lgb.Dataset(data = X, label = y)

# Set parameters
params <- list(
  objective = "regression",
  metric = "rmse",
  max_depth = 2,
  num_leaves = 4,
  learning_rate = 0.1,
  verbose = -1
)

# Train model
lgb_model <- lgb.train(
  params = params,
  data = dtrain,
  nrounds = 50
)

# Create Q-SHAP explainer
explainer <- gazer(lgb_model)

# Calculate feature-specific R^2 values
result <- rsq(explainer, X, y)

# Calculate model R^2 for verification
ypred <- predict(lgb_model, X)
sst <- sum((y - mean(y))^2)
sse <- sum((y - ypred)^2)
model_rsq <- 1 - sse/sst

# Print results
print(result)
print(paste("Total R^2:", round(sum(feature_rsq(result)), 4)))
print(paste("Model R^2:", round(model_rsq, 4)))

# Visualize
plot(
  result,
  label = colnames(X),
  rotation=45,
  color_map_name = "Greens",
  title = "Feature-Specific R² (LightGBM)"
)
```

</details>

## Example with CatBoost

<details>
<summary>Installation notes and example</summary>

CatBoost support in `qshap` is an optional runtime backend. It uses the official
R `catboost` package directly; it does not call the Python package. For platform-specific installation commands, see the standalone
[CatBoost R installation guide](docs/CATBOOST_INSTALLATION.md), which includes
official binary URLs and source-build instructions.

After installation, train a `catboost.Model` in R, pass it to `gazer()`, and
compute feature-specific R-squared values with `rsq()`:

Numeric scalar regression models support all three CatBoost grow policies.
`SymmetricTree` uses the optimized cached backend, while `Depthwise` and
`Lossguide` automatically fall back to the general-tree implementation.
Float32 split boundaries and `nan_mode` routing are preserved. Models that
contain categorical/CTR splits are rejected explicitly because those splits
cannot be represented as raw numeric input-column thresholds.

```r
# Load required libraries
library(catboost)
library(qshap)

# Load the same Boston Housing dataset used above
data(Boston, package = "MASS")

X <- as.matrix(Boston[, -14])  # All columns except medv (target)
y <- Boston$medv

# Create CatBoost dataset and train model
pool <- catboost.load_pool(data = X, label = y)

params <- list(
  loss_function = "RMSE",
  iterations = 50,
  depth = 2,
  learning_rate = 0.1,
  verbose = 0,
  allow_writing_files = FALSE
)

model <- catboost.train(pool, params = params)

# Create Q-SHAP explainer. qshap dispatches to gazer.catboost.Model(),
# exports the fitted CatBoost model to JSON, and parses the tree structure.
explainer <- gazer(model)

# Calculate feature-specific R^2 values
result <- rsq(explainer, X, y)

# Print results
print(result)

# Calculate model R^2 for verification
ypred <- catboost.predict(model, pool)
sst <- sum((y - mean(y))^2)
sse <- sum((y - ypred)^2)
model_rsq <- 1 - sse/sst

print(paste("Total R²:", round(sum(feature_rsq(result)), 4)))
print(paste("Model R²:", round(model_rsq, 4)))

# Visualize
plot(
  result,
  label = colnames(X),
  rotation = 45,
  color_map_name = "Oranges",
  title = "Feature-Specific R² (CatBoost)"
)
```

</details>

## Advanced Usage

### Parallel Processing

For large datasets, use parallel processing to speed up calculations:

```r
# Use 4 cores for parallel processing
rsq.result <- rsq(explainer, X, y, ncore = 4)

# Use all available cores
rsq.result <- rsq(explainer, X, y, ncore = -1)
```

### Sampling Large Datasets

When working with very large datasets, you can sample a subset:

```r
# Sample 512 observations
rsq.result <- rsq(explainer, X, y, nsample = 512, random_state = 42)

# Or use a fraction of the data
rsq.result <- rsq(explainer, X, y, nfrac = 0.1, random_state = 42)
```

### Visualization Options

The package provides multiple visualization functions accessible through the `plot()` method:

```r
# Standard bar plot
feature_names <- colnames(X)

plot(rsq.result, label = feature_names, color_map_name = "Blues", rotation=45)

# Horizontal bar plot
plot(rsq.result, label = feature_names, horizontal = TRUE)

# Elbow plot (top features)
plot(rsq.result, type = "elbow", label = feature_names, max_comp = 10, rotation=45)

# Cumulative explained variance
plot(rsq.result, type = "cumu", label = feature_names, max_comp = 10)

# Generalized correlation (sqrt of R²)
plot(rsq.result, type = "gcorr", label = feature_names, rotation=45)
```

## API Reference

### Main Functions

- `gazer(model)`: Create a Q-SHAP explainer from a trained model (XGBoost, LightGBM, or CatBoost)
  - Returns a `qshap_tree_explainer` object with `print()` and `summary()` methods
- `rsq(explainer, X, y, ...)`: Calculate feature-specific R² values
  - Returns a `qshap_result` object with enhanced formatting and methods
  - Automatically extracts feature names and includes metadata
  - Provides `print()`, `summary()`, and `as.data.frame()` methods
- `qshap_result(rsq, feature_names, ...)`: Create a Q-SHAP result object
  - Returns a `qshap_result` object with `print()`, `summary()`, and `as.data.frame()` methods
- `loss(explainer, X, y)`: Calculate feature-specific loss contributions


### S3 Classes

The package uses a formal S3 class system for better structure and usability:

#### `qshap_tree_explainer`

Created by `gazer()`. Contains the preprocessed model information for fast SHAP computation.

```r
explainer <- gazer(model)

# Print summary information
print(explainer)
#> <qshap_tree_explainer>
#>   Model type: xgboost
#>   Number of trees: 50
#>   Max depth: 2
#>   Base score: 22.5328 

# Detailed summary, available as structured data
explainer_summary <- summary(explainer)
explainer_summary$n_trees
explainer_summary$node_count_summary
print(explainer_summary)
```

#### `qshap_result`

Stores Q-SHAP R² results with rich metadata and convenient methods.

```r
# Use rsq() to calculate feature-specific R² values
result <- rsq(explainer, X, y)
feature_rsq(result)  # Named contributions in feature order

# Print top contributing features (default: top 10)
print(result)
#> <qshap_result>
#>  Total R²: 0.9082 
#>  Number of features: 13 
#>  Number of samples: 506 

#> Top 10 features by R²:
#> Feature R_squared
#>   lstat 0.4606137
#>      rm 0.3148459
#>     ...

# Save all summary statistics and feature contributions
result_summary <- summary(result)
result_summary$rsq_distribution
result_summary$features
print(result_summary, n = 5)  # Display five features; all remain in the summary

# Convert to data frame for further analysis
df <- as.data.frame(result)
```

`summary(explainer)` returns a `summary.qshap_tree_explainer` object with model
information, node-count statistics across all trees, and precomputation
dimensions. `summary(result)` returns a `summary.qshap_result` object with the
total R², sample and feature counts, the complete feature contribution table,
distribution statistics, and optional local-matrix dimensions. Assignment is
silent; entering the summary directly displays it through its `print()` method.
Stored values retain full numerical precision. Use `print(..., digits = 4)` to
change display precision, and `print(result_summary, n = 5)` to limit the number
of displayed features. The reported count above R² = 0.01 is descriptive.

### Visualization Functions

The recommended way to visualize Q-SHAP results is using the standard R `plot()` method:

- `plot(x, type = "rsq", ...)`: Bar plot of R² values (default)
- `plot(x, type = "elbow", ...)`: Elbow plot of top features
- `plot(x, type = "cumu", ...)`: Cumulative explained variance plot
- `plot(x, type = "gcorr", ...)`: Generalized correlation plot
- `plot(x, type = "hist", ...)`: Histogram of R² values



## Citation

**Software paper**

```bibtex
@misc{jiang2026qshap,
  author        = {Jiang, Zhongli and Zhang, Min and Zhang, Dabao},
  title         = {{qshap}: Fast Shapley Decomposition of {$R^2$} for Gradient-Boosted Trees},
  year          = {2026},
  eprint        = {2608.24104},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ML},
  doi           = {10.48550/arXiv.2608.24104},
  url           = {https://arxiv.org/abs/2608.24104v2}
}
```

**Method paper**

```bibtex
@inproceedings{10.5555/3762387.3762469,
author = {Jiang, Zhongli and Zhang, Min and Zhang, Dabao},
title = {Fast calculation of feature contributions in boosting trees},
year = {2025},
publisher = {JMLR.org},
numpages = {17},
location = {Rio de Janeiro, Brazil},
series = {UAI '25}
}

```

## Reference

- Jiang, Z., Zhang, M., & Zhang, D. (2026). qshap: Fast Shapley Decomposition of R² for Gradient-Boosted Trees. [arXiv:2608.24104v2](https://arxiv.org/abs/2608.24104v2).
- Jiang, Z., Zhang, M., & Zhang, D. (2025). Fast calculation of feature contributions in boosting trees. *Proceedings of the 41st Conference on Uncertainty in Artificial Intelligence (UAI)*, 82:1859 - 1875


## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
