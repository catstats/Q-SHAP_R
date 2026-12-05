#ifndef QSHAP_UTILS_H
#define QSHAP_UTILS_H

#include <RcppEigen.h>
#include <Rcpp.h>
#include <Eigen/Dense>
#include <complex>
#include <cmath>
#include <vector>

// [[Rcpp::depends(RcppEigen)]]

enum class SplitType { Numeric, XGBoost, LightGBMNone, LightGBMNaN, LightGBMZero };

struct SplitRule {
    SplitType type = SplitType::Numeric;
    bool default_left = false;

    bool goes_left(double value, double threshold) const {
        switch (type) {
        case SplitType::XGBoost:
            return std::isnan(value) ? default_left :
                static_cast<float>(value) < static_cast<float>(threshold);
        case SplitType::Numeric:
            return std::isnan(value) ? default_left : value <= threshold;
        default:
            // LightGBM omits dense near-zero entries when building prediction rows.
            // kZeroThreshold is a float constant in LightGBM, even for double input.
            if (std::isnan(value))
                return type == SplitType::LightGBMNone ? 0.0 <= threshold : default_left;
            if (std::abs(value) <= 1e-35f)
                return type == SplitType::LightGBMZero ? default_left : 0.0 <= threshold;
            return value <= threshold;
        }
    }
};

struct TreeSummary {
    Eigen::VectorXi children_left;
    Eigen::VectorXi children_right;
    Eigen::VectorXi feature;
    Eigen::VectorXi feature_uniq;
    Eigen::VectorXd threshold;
    int max_depth;
    Eigen::VectorXd sample_weight;
    Eigen::VectorXd init_prediction;
    std::vector<SplitRule> split_rules;
    std::vector<int> roots{0};
    int node_count;
};

struct SimpleTree {
    Eigen::VectorXi children_left;
    Eigen::VectorXi children_right;
    Eigen::VectorXi feature;
    Eigen::VectorXd threshold;
    int max_depth;
    Eigen::VectorXd n_node_samples;
    Eigen::VectorXd value;
    int node_count;
};

TreeSummary list_to_tree_summary(const Rcpp::List& tree_summary_list);

Eigen::VectorXd inv_binom_coef(int d);

Eigen::MatrixXcd complex_v_invc_degree(int d);

// [[Rcpp::export]]
Eigen::MatrixXcd store_complex_v_invc(int d);

// [[Rcpp::export]]
Eigen::MatrixXcd store_complex_root(int d);

double complex_dot_v2(const Eigen::VectorXcd& p, const Eigen::VectorXcd& v_invc, int d);

void traversal_weight(
    const Eigen::VectorXd& x,
    int v,
    Eigen::VectorXd& w,
    const Eigen::VectorXi& children_left,
    const Eigen::VectorXi& children_right,
    const Eigen::VectorXi& feature,
    const Eigen::VectorXd& threshold,
    const std::vector<SplitRule>& split_rules,
    const Eigen::VectorXd& sample_weight,
    const Eigen::VectorXi& leaf_ind,
    Eigen::MatrixXd& w_res,
    Eigen::MatrixXi& w_ind,
    int depth,
    Eigen::VectorXi& met_feature
);

std::pair<Eigen::MatrixXd, Eigen::MatrixXi> weight(
    const Eigen::VectorXd& x,
    const TreeSummary& summary_tree
);

#endif
