"""Comprehensive catalog of 62 data science models structured under 11 classifications.

Each model defines explicit Data Contract preconditions (inspired by Breck et al. MLSys 2019
and Sambasivan et al. CHI 2021) used by the compatibility validator to check whether an
uploaded dataset can be applied to the selected model or to any model at all.
"""

from __future__ import annotations

from typing import Any, Dict, List

MODEL_CATEGORIES: List[Dict[str, Any]] = [
    {
        "id": "regression",
        "name": "Supervised Learning — Regression",
        "short_name": "Regression",
        "description": "Predict continuous numerical values (prices, temperatures, sales, measurements) from input features.",
        "modality": "tabular",
    },
    {
        "id": "classification",
        "name": "Supervised Learning — Classification",
        "short_name": "Classification",
        "description": "Predict discrete categories, classes, or probabilities (churn, fraud, diagnosis, species).",
        "modality": "tabular",
    },
    {
        "id": "clustering",
        "name": "Unsupervised Learning — Clustering & Segmentation",
        "short_name": "Clustering",
        "description": "Discover natural groupings and segments in unlabeled numerical data.",
        "modality": "tabular",
    },
    {
        "id": "dimensionality_reduction",
        "name": "Unsupervised — Dimensionality Reduction & Manifold",
        "short_name": "Dim. Reduction",
        "description": "Compress high-dimensional datasets into interpretable components or 2D/3D embeddings.",
        "modality": "tabular",
    },
    {
        "id": "anomaly_detection",
        "name": "Anomaly & Outlier Detection",
        "short_name": "Anomaly Detection",
        "description": "Identify rare, unusual, or potentially fraudulent observations without labeled anomalies.",
        "modality": "tabular",
    },
    {
        "id": "time_series",
        "name": "Time Series Analysis & Forecasting",
        "short_name": "Time Series",
        "description": "Decompose seasonal patterns and forecast future values with strict chronological validation.",
        "modality": "time_series",
    },
    {
        "id": "statistical_econometrics",
        "name": "Statistical Modeling, Hypothesis Testing & Econometrics",
        "short_name": "Statistics & Econometrics",
        "description": "Classical parametric and non-parametric inference, p-values, confidence intervals, and diagnostics.",
        "modality": "tabular",
    },
    {
        "id": "nlp",
        "name": "Natural Language Processing (NLP) & Text Analytics",
        "short_name": "NLP & Text",
        "description": "Extract topics, keywords, clusters, readability, and classifications from unstructured text or documents.",
        "modality": "text",
    },
    {
        "id": "association_rules",
        "name": "Association Rules & Market Basket Analysis",
        "short_name": "Association Rules",
        "description": "Uncover frequent co-occurrence patterns and if-then rules in transactional or binary basket data.",
        "modality": "transactional",
    },
    {
        "id": "survival_analysis",
        "name": "Survival Analysis & Reliability Modeling",
        "short_name": "Survival Analysis",
        "description": "Model time-to-event outcomes with censored observations (clinical trials, churn, equipment failure).",
        "modality": "survival",
    },
    {
        "id": "automl",
        "name": "AutoML & Multi-Model Benchmark Arenas",
        "short_name": "AutoML Arenas",
        "description": "Automatically benchmark multiple candidate algorithms side-by-side under Leakage-Guarded cross-validation.",
        "modality": "tabular",
    },
]

# Each model contract specifies:
# - id, name, category, summary, plain_guide, complexity ('Beginner' | 'Intermediate' | 'Advanced')
# - contract:
#     modalities: list of accepted dataset modalities ('tabular', 'text', 'time_series', 'transactional', 'survival')
#     min_rows: int
#     min_numeric_features: int
#     min_total_features: int
#     requires_target: bool
#     target_type: None | 'numeric' | 'categorical' | 'non_negative_numeric'
#     requires_non_negative_features: bool
#     requires_datetime_col: bool
#     requires_text_col: bool
#     requires_group_col: bool (for t-test / ANOVA)
#     requires_two_categoricals: bool (for Chi-Square)
#     requires_survival_cols: bool (duration + event)
#     requires_transaction_format: bool
# - params: list of configurable hyperparameter specs

MODELS: List[Dict[str, Any]] = [
    # ================= 1. REGRESSION (12 models) =================
    {
        "id": "linear_regression",
        "name": "Ordinary Least Squares (Linear Regression)",
        "category": "regression",
        "complexity": "Beginner",
        "summary": "Fits a linear hyperplane minimizing squared prediction errors.",
        "plain_guide": "Best baseline when you expect a straight-line relationship between inputs and a numeric outcome.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 10,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "ridge_regression",
        "name": "Ridge Regression (L2 Regularized)",
        "category": "regression",
        "complexity": "Beginner",
        "summary": "Linear regression with L2 penalty to stabilize correlated predictors.",
        "plain_guide": "Use instead of Linear Regression when features are correlated or you want to reduce overfitting.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 10,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "alpha", "label": "Regularization (alpha)", "type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "step": 0.5},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "lasso_regression",
        "name": "Lasso Regression (L1 Feature Selection)",
        "category": "regression",
        "complexity": "Intermediate",
        "summary": "Linear regression with L1 penalty that shrinks weak feature weights to exactly zero.",
        "plain_guide": "Great when you have many columns and want the model to automatically discard irrelevant predictors.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 10,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "alpha", "label": "Regularization (alpha)", "type": "float", "default": 0.1, "min": 0.001, "max": 10.0, "step": 0.05},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "elasticnet_regression",
        "name": "ElasticNet Regression (L1 + L2)",
        "category": "regression",
        "complexity": "Intermediate",
        "summary": "Combines Ridge and Lasso penalties for correlated high-dimensional predictors.",
        "plain_guide": "Balances automatic feature selection (Lasso) with stability under correlated features (Ridge).",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 10,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "alpha", "label": "Regularization (alpha)", "type": "float", "default": 0.1, "min": 0.001, "max": 10.0, "step": 0.05},
            {"name": "l1_ratio", "label": "L1 Ratio", "type": "float", "default": 0.5, "min": 0.1, "max": 0.9, "step": 0.1},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "polynomial_regression",
        "name": "Polynomial Regression (Non-Linear Ridge)",
        "category": "regression",
        "complexity": "Intermediate",
        "summary": "Expands numeric predictors with polynomial interaction terms fitted with Ridge regularization.",
        "plain_guide": "Captures curved, non-linear trends while keeping a transparent mathematical form.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_numeric_features": 1,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "degree", "label": "Polynomial Degree", "type": "int", "default": 2, "min": 2, "max": 3, "step": 1},
            {"name": "alpha", "label": "Ridge Alpha", "type": "float", "default": 1.0, "min": 0.01, "max": 50.0, "step": 0.5},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "decision_tree_regressor",
        "name": "Decision Tree Regressor",
        "category": "regression",
        "complexity": "Beginner",
        "summary": "Partitions data using interpretable if-then splitting rules.",
        "plain_guide": "Easy to understand and handles non-linear patterns automatically without scaling.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 12,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "max_depth", "label": "Max Tree Depth", "type": "int", "default": 6, "min": 2, "max": 20, "step": 1},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "random_forest_regressor",
        "name": "Random Forest Regressor",
        "category": "regression",
        "complexity": "Beginner",
        "summary": "Bagged ensemble of decision trees delivering robust, low-variance predictions.",
        "plain_guide": "One of the strongest general-purpose models for mixed tabular datasets with minimal tuning.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "n_estimators", "label": "Number of Trees", "type": "int", "default": 100, "min": 20, "max": 300, "step": 20},
            {"name": "max_depth", "label": "Max Depth (0 = auto)", "type": "int", "default": 0, "min": 0, "max": 30, "step": 2},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "xgboost_regressor",
        "name": "XGBoost Regressor (Gradient Boosted Trees)",
        "category": "regression",
        "complexity": "Advanced",
        "summary": "Regularized extreme gradient boosting engineered for high tabular accuracy.",
        "plain_guide": "Industry standard for structured tabular data competitions and high-accuracy forecasting.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 20,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "n_estimators", "label": "Boosting Rounds", "type": "int", "default": 100, "min": 20, "max": 300, "step": 20},
            {"name": "learning_rate", "label": "Learning Rate", "type": "float", "default": 0.1, "min": 0.01, "max": 0.5, "step": 0.02},
            {"name": "max_depth", "label": "Max Tree Depth", "type": "int", "default": 5, "min": 2, "max": 12, "step": 1},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "lightgbm_regressor",
        "name": "LightGBM Regressor",
        "category": "regression",
        "complexity": "Advanced",
        "summary": "Leaf-wise histogram gradient boosting optimized for speed and large tables.",
        "plain_guide": "Fast, accurate gradient boosting ideal for medium-to-large tabular datasets.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 25,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "n_estimators", "label": "Boosting Rounds", "type": "int", "default": 100, "min": 20, "max": 300, "step": 20},
            {"name": "learning_rate", "label": "Learning Rate", "type": "float", "default": 0.1, "min": 0.01, "max": 0.5, "step": 0.02},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "svr_regressor",
        "name": "Support Vector Regression (SVR — RBF Kernel)",
        "category": "regression",
        "complexity": "Intermediate",
        "summary": "Kernel-based margin regression effective for smooth non-linear functions.",
        "plain_guide": "Works well on smaller-to-medium clean numeric datasets with complex smooth curves.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "C", "label": "Regularization (C)", "type": "float", "default": 10.0, "min": 0.1, "max": 100.0, "step": 1.0},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "knn_regressor",
        "name": "K-Nearest Neighbors (KNN) Regressor",
        "category": "regression",
        "complexity": "Beginner",
        "summary": "Predicts values by averaging the k closest training observations.",
        "plain_guide": "Intuitive instance-based model: similar records produce similar predictions.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "n_neighbors", "label": "Neighbors (k)", "type": "int", "default": 5, "min": 2, "max": 25, "step": 1},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "mlp_regressor",
        "name": "Multi-Layer Perceptron (Neural Network Regressor)",
        "category": "regression",
        "complexity": "Advanced",
        "summary": "Feed-forward deep neural network with ReLU hidden layers.",
        "plain_guide": "Learns intricate non-linear representations when you have sufficient training samples.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 30,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "hidden_units", "label": "Hidden Layer Size", "type": "int", "default": 64, "min": 16, "max": 256, "step": 16},
            {"name": "max_iter", "label": "Max Epochs", "type": "int", "default": 300, "min": 100, "max": 800, "step": 50},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "poisson_regressor",
        "name": "Poisson GLM Regressor (Count Data)",
        "category": "regression",
        "complexity": "Advanced",
        "summary": "Generalized Linear Model with log link specifically for non-negative count/rate targets.",
        "plain_guide": "Use for non-negative targets like counts, claims, visits, or positive prices (rejects negative targets).",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "non_negative_numeric",
        },
        "params": [
            {"name": "alpha", "label": "L2 Penalty (alpha)", "type": "float", "default": 0.1, "min": 0.0, "max": 10.0, "step": 0.1},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },

    # ================= 2. CLASSIFICATION (12 models) =================
    {
        "id": "logistic_regression",
        "name": "Logistic Regression",
        "category": "classification",
        "complexity": "Beginner",
        "summary": "Probabilistic linear classifier estimating log-odds for binary or multiclass outcomes.",
        "plain_guide": "The gold-standard interpretable baseline for predicting Yes/No or multi-category outcomes.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "C", "label": "Inverse Regularization (C)", "type": "float", "default": 1.0, "min": 0.05, "max": 20.0, "step": 0.25},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "lda_classifier",
        "name": "Linear Discriminant Analysis (LDA)",
        "category": "classification",
        "complexity": "Intermediate",
        "summary": "Projects features onto axes maximizing class separability under Gaussian covariance.",
        "plain_guide": "Fast classical statistical classifier well-suited for continuous numeric predictors.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "gaussian_nb",
        "name": "Gaussian Naive Bayes",
        "category": "classification",
        "complexity": "Beginner",
        "summary": "Fast probabilistic classifier assuming conditionally independent Gaussian features.",
        "plain_guide": "Instant probabilistic baseline that works surprisingly well even on small datasets.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 12,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "multinomial_nb",
        "name": "Multinomial Naive Bayes (Non-Negative Features)",
        "category": "classification",
        "complexity": "Intermediate",
        "summary": "Probabilistic classifier built specifically for non-negative count or frequency features.",
        "plain_guide": "Requires all numeric features to be >= 0 (counts, frequencies, positive measurements).",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 12,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
            "requires_non_negative_features": True,
        },
        "params": [
            {"name": "alpha", "label": "Laplace Smoothing (alpha)", "type": "float", "default": 1.0, "min": 0.01, "max": 5.0, "step": 0.1},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "decision_tree_classifier",
        "name": "Decision Tree Classifier",
        "category": "classification",
        "complexity": "Beginner",
        "summary": "Rule-based hierarchical tree classifier maximizing Gini purity.",
        "plain_guide": "Produces transparent decision rules and naturally captures feature interactions.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "max_depth", "label": "Max Tree Depth", "type": "int", "default": 6, "min": 2, "max": 20, "step": 1},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "random_forest_classifier",
        "name": "Random Forest Classifier",
        "category": "classification",
        "complexity": "Beginner",
        "summary": "Ensemble of randomized decision trees voting on class predictions.",
        "plain_guide": "Highly reliable default for classification; resists overfitting and provides clear feature importances.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 20,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "n_estimators", "label": "Number of Trees", "type": "int", "default": 100, "min": 20, "max": 300, "step": 20},
            {"name": "max_depth", "label": "Max Depth (0 = auto)", "type": "int", "default": 0, "min": 0, "max": 30, "step": 2},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "extra_trees_classifier",
        "name": "Extra Trees Classifier (Extremely Randomized)",
        "category": "classification",
        "complexity": "Intermediate",
        "summary": "Randomized split-threshold forest reducing variance on noisy tabular features.",
        "plain_guide": "Faster than Random Forest and often smoother when input features contain measurement noise.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 20,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "n_estimators", "label": "Number of Trees", "type": "int", "default": 100, "min": 20, "max": 300, "step": 20},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "xgboost_classifier",
        "name": "XGBoost Classifier",
        "category": "classification",
        "complexity": "Advanced",
        "summary": "Regularized gradient boosted trees for top-tier binary and multiclass classification.",
        "plain_guide": "Excels at complex tabular classification such as churn, fraud, or risk scoring.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 20,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "n_estimators", "label": "Boosting Rounds", "type": "int", "default": 100, "min": 20, "max": 300, "step": 20},
            {"name": "learning_rate", "label": "Learning Rate", "type": "float", "default": 0.1, "min": 0.01, "max": 0.5, "step": 0.02},
            {"name": "max_depth", "label": "Max Tree Depth", "type": "int", "default": 5, "min": 2, "max": 12, "step": 1},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "lightgbm_classifier",
        "name": "LightGBM Classifier",
        "category": "classification",
        "complexity": "Advanced",
        "summary": "Fast histogram gradient boosting classifier built for large tabular data.",
        "plain_guide": "High speed and accuracy on medium-to-large datasets with many columns.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 25,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "n_estimators", "label": "Boosting Rounds", "type": "int", "default": 100, "min": 20, "max": 300, "step": 20},
            {"name": "learning_rate", "label": "Learning Rate", "type": "float", "default": 0.1, "min": 0.01, "max": 0.5, "step": 0.02},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "svm_classifier",
        "name": "Support Vector Machine (SVC — RBF Kernel)",
        "category": "classification",
        "complexity": "Intermediate",
        "summary": "Maximum-margin kernel classifier with calibrated probability estimates.",
        "plain_guide": "Strong boundary separation for compact datasets with subtle non-linear class borders.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "C", "label": "Margin Penalty (C)", "type": "float", "default": 1.0, "min": 0.1, "max": 50.0, "step": 0.5},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "knn_classifier",
        "name": "K-Nearest Neighbors (KNN) Classifier",
        "category": "classification",
        "complexity": "Beginner",
        "summary": "Assigns class labels by majority vote of the k nearest scaled observations.",
        "plain_guide": "Simple, non-parametric classifier useful when classes form local neighborhoods.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "n_neighbors", "label": "Neighbors (k)", "type": "int", "default": 5, "min": 2, "max": 25, "step": 1},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "mlp_classifier",
        "name": "Multi-Layer Perceptron (Neural Network Classifier)",
        "category": "classification",
        "complexity": "Advanced",
        "summary": "Feed-forward neural network learning deep non-linear classification boundaries.",
        "plain_guide": "Flexible neural classifier for complex patterns once you have enough labeled rows.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 30,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "hidden_units", "label": "Hidden Layer Size", "type": "int", "default": 64, "min": 16, "max": 256, "step": 16},
            {"name": "max_iter", "label": "Max Epochs", "type": "int", "default": 300, "min": 100, "max": 800, "step": 50},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },

    # ================= 3. CLUSTERING (6 models) =================
    {
        "id": "kmeans_clustering",
        "name": "K-Means Clustering",
        "category": "clustering",
        "complexity": "Beginner",
        "summary": "Partitions observations into k spherical clusters with automatic Silhouette diagnostics.",
        "plain_guide": "Best starting point for customer segmentation or grouping similar records.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 10,
            "min_numeric_features": 2,
            "requires_target": False,
        },
        "params": [
            {"name": "n_clusters", "label": "Clusters (k)", "type": "int", "default": 3, "min": 2, "max": 12, "step": 1},
        ],
    },
    {
        "id": "minibatch_kmeans",
        "name": "Mini-Batch K-Means",
        "category": "clustering",
        "complexity": "Intermediate",
        "summary": "Scalable stochastic variant of K-Means optimized for larger datasets.",
        "plain_guide": "Delivers K-Means-style clusters much faster on thousands of rows.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_numeric_features": 2,
            "requires_target": False,
        },
        "params": [
            {"name": "n_clusters", "label": "Clusters (k)", "type": "int", "default": 3, "min": 2, "max": 12, "step": 1},
        ],
    },
    {
        "id": "agglomerative_clustering",
        "name": "Hierarchical / Agglomerative Clustering",
        "category": "clustering",
        "complexity": "Intermediate",
        "summary": "Bottom-up Ward linkage merging closest pairs into a nested hierarchy.",
        "plain_guide": "Reveals nested group structures without assuming random initial centroids.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 10,
            "min_numeric_features": 2,
            "requires_target": False,
        },
        "params": [
            {"name": "n_clusters", "label": "Clusters (k)", "type": "int", "default": 3, "min": 2, "max": 12, "step": 1},
        ],
    },
    {
        "id": "dbscan_clustering",
        "name": "DBSCAN (Density-Based Clustering)",
        "category": "clustering",
        "complexity": "Intermediate",
        "summary": "Discovers arbitrarily shaped clusters and isolates low-density noise points automatically.",
        "plain_guide": "Use when you do not know how many clusters exist or expect irregular shapes and outliers.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 12,
            "min_numeric_features": 2,
            "requires_target": False,
        },
        "params": [
            {"name": "eps", "label": "Neighborhood Radius (eps)", "type": "float", "default": 0.8, "min": 0.1, "max": 5.0, "step": 0.1},
            {"name": "min_samples", "label": "Min Core Samples", "type": "int", "default": 5, "min": 2, "max": 20, "step": 1},
        ],
    },
    {
        "id": "gmm_clustering",
        "name": "Gaussian Mixture Model (GMM)",
        "category": "clustering",
        "complexity": "Advanced",
        "summary": "Probabilistic soft clustering modeling elliptical Gaussian subpopulations with AIC/BIC.",
        "plain_guide": "Outputs soft membership probabilities for each cluster instead of hard assignments.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_numeric_features": 2,
            "requires_target": False,
        },
        "params": [
            {"name": "n_clusters", "label": "Mixture Components", "type": "int", "default": 3, "min": 2, "max": 10, "step": 1},
        ],
    },
    {
        "id": "spectral_clustering",
        "name": "Spectral Clustering",
        "category": "clustering",
        "complexity": "Advanced",
        "summary": "Graph Laplacian eigendecomposition clustering for non-convex manifolds.",
        "plain_guide": "Finds complex connected structures that standard distance-to-center K-Means misses.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_numeric_features": 2,
            "requires_target": False,
        },
        "params": [
            {"name": "n_clusters", "label": "Clusters (k)", "type": "int", "default": 3, "min": 2, "max": 10, "step": 1},
        ],
    },

    # ================= 4. DIMENSIONALITY REDUCTION (5 models) =================
    {
        "id": "pca",
        "name": "Principal Component Analysis (PCA)",
        "category": "dimensionality_reduction",
        "complexity": "Beginner",
        "summary": "Orthogonal linear projection capturing maximum variance with scree diagnostics.",
        "plain_guide": "Compresses many correlated numeric columns into a few uncorrelated summary axes.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 10,
            "min_numeric_features": 2,
            "requires_target": False,
        },
        "params": [
            {"name": "n_components", "label": "Components", "type": "int", "default": 2, "min": 2, "max": 10, "step": 1},
        ],
    },
    {
        "id": "truncated_svd",
        "name": "Truncated SVD (LSA / Sparse Decomposition)",
        "category": "dimensionality_reduction",
        "complexity": "Intermediate",
        "summary": "Singular Value Decomposition without mean-centering, ideal for wide or sparse tables.",
        "plain_guide": "Similar to PCA but works cleanly on sparse count matrices without destroying sparsity.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 10,
            "min_numeric_features": 2,
            "requires_target": False,
        },
        "params": [
            {"name": "n_components", "label": "Components", "type": "int", "default": 2, "min": 2, "max": 10, "step": 1},
        ],
    },
    {
        "id": "nmf_reduction",
        "name": "Non-Negative Matrix Factorization (NMF)",
        "category": "dimensionality_reduction",
        "complexity": "Intermediate",
        "summary": "Additive parts-based factorization requiring strictly non-negative features.",
        "plain_guide": "Produces purely positive, intuitive additive components (requires all numeric inputs >= 0).",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 10,
            "min_numeric_features": 2,
            "requires_target": False,
            "requires_non_negative_features": True,
        },
        "params": [
            {"name": "n_components", "label": "Components", "type": "int", "default": 2, "min": 2, "max": 8, "step": 1},
        ],
    },
    {
        "id": "tsne",
        "name": "t-SNE (Non-Linear Manifold Embedding)",
        "category": "dimensionality_reduction",
        "complexity": "Advanced",
        "summary": "Probabilistic neighborhood embedding revealing local cluster structure in 2D.",
        "plain_guide": "Visualizes complex multi-dimensional clusters on a clean 2D map.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_numeric_features": 2,
            "requires_target": False,
        },
        "params": [
            {"name": "perplexity", "label": "Perplexity", "type": "float", "default": 15.0, "min": 5.0, "max": 50.0, "step": 5.0},
        ],
    },
    {
        "id": "factor_analysis",
        "name": "Factor Analysis (Latent Variable Model)",
        "category": "dimensionality_reduction",
        "complexity": "Intermediate",
        "summary": "Models observed variables as linear combinations of underlying latent factors plus noise.",
        "plain_guide": "Popular in psychometrics, surveys, and economics to uncover hidden driving factors.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_numeric_features": 3,
            "requires_target": False,
        },
        "params": [
            {"name": "n_components", "label": "Latent Factors", "type": "int", "default": 2, "min": 2, "max": 8, "step": 1},
        ],
    },

    # ================= 5. ANOMALY DETECTION (4 models) =================
    {
        "id": "isolation_forest",
        "name": "Isolation Forest",
        "category": "anomaly_detection",
        "complexity": "Beginner",
        "summary": "Isolates anomalies via random feature splits; outliers require fewer splits to separate.",
        "plain_guide": "Fast, reliable default for spotting unusual rows, sensor faults, or fraudulent records.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_numeric_features": 1,
            "requires_target": False,
        },
        "params": [
            {"name": "contamination", "label": "Expected Outlier Fraction", "type": "float", "default": 0.05, "min": 0.01, "max": 0.3, "step": 0.01},
        ],
    },
    {
        "id": "local_outlier_factor",
        "name": "Local Outlier Factor (LOF)",
        "category": "anomaly_detection",
        "complexity": "Intermediate",
        "summary": "Compares local density around each point against the density of its neighbors.",
        "plain_guide": "Detects subtle local anomalies that look normal globally but stand out within their neighborhood.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_numeric_features": 1,
            "requires_target": False,
        },
        "params": [
            {"name": "n_neighbors", "label": "Neighbors", "type": "int", "default": 15, "min": 5, "max": 50, "step": 5},
            {"name": "contamination", "label": "Expected Outlier Fraction", "type": "float", "default": 0.05, "min": 0.01, "max": 0.3, "step": 0.01},
        ],
    },
    {
        "id": "one_class_svm",
        "name": "One-Class SVM",
        "category": "anomaly_detection",
        "complexity": "Advanced",
        "summary": "Learns a tight RBF kernel boundary enclosing normal observations.",
        "plain_guide": "Useful for novelty detection when normal records occupy a tight non-linear region.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 15,
            "min_numeric_features": 1,
            "requires_target": False,
        },
        "params": [
            {"name": "nu", "label": "Outlier Upper Bound (nu)", "type": "float", "default": 0.05, "min": 0.01, "max": 0.3, "step": 0.01},
        ],
    },
    {
        "id": "elliptic_envelope",
        "name": "Elliptic Envelope (Robust Covariance)",
        "category": "anomaly_detection",
        "complexity": "Intermediate",
        "summary": "Fits a robust Mahalanobis distance ellipse assuming roughly Gaussian normal data.",
        "plain_guide": "Statistical multivariate outlier detector ideal for bell-shaped measurement features.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 20,
            "min_numeric_features": 2,
            "requires_target": False,
        },
        "params": [
            {"name": "contamination", "label": "Expected Outlier Fraction", "type": "float", "default": 0.05, "min": 0.01, "max": 0.3, "step": 0.01},
        ],
    },

    # ================= 6. TIME SERIES (5 models) =================
    {
        "id": "seasonal_decomposition",
        "name": "Seasonal-Trend Decomposition (Additive/Multiplicative)",
        "category": "time_series",
        "complexity": "Beginner",
        "summary": "Separates a time series into underlying Trend, Seasonal cycle, and Residual noise.",
        "plain_guide": "Start here to visualize whether your time-ordered data has trend and repeating seasonality.",
        "contract": {
            "modalities": ["tabular", "time_series"],
            "min_rows": 12,
            "min_numeric_features": 1,
            "requires_target": True,
            "target_type": "numeric",
            "requires_datetime_col": True,
        },
        "params": [
            {"name": "period", "label": "Seasonal Period", "type": "int", "default": 12, "min": 2, "max": 52, "step": 1},
        ],
    },
    {
        "id": "holt_winters",
        "name": "Holt-Winters Exponential Smoothing",
        "category": "time_series",
        "complexity": "Beginner",
        "summary": "Forecasts level, trend, and seasonal components with chronological holdout validation.",
        "plain_guide": "Reliable classical forecaster for business sales, demand, or monthly KPIs.",
        "contract": {
            "modalities": ["tabular", "time_series"],
            "min_rows": 16,
            "min_numeric_features": 1,
            "requires_target": True,
            "target_type": "numeric",
            "requires_datetime_col": True,
        },
        "params": [
            {"name": "horizon", "label": "Forecast Horizon (Steps)", "type": "int", "default": 6, "min": 1, "max": 36, "step": 1},
            {"name": "seasonal_periods", "label": "Seasonal Period (0=none)", "type": "int", "default": 12, "min": 0, "max": 52, "step": 1},
        ],
    },
    {
        "id": "arima",
        "name": "ARIMA Forecaster",
        "category": "time_series",
        "complexity": "Intermediate",
        "summary": "AutoRegressive Integrated Moving Average model with 95% confidence intervals.",
        "plain_guide": "Classic econometric time-series forecaster capturing autocorrelation and trend.",
        "contract": {
            "modalities": ["tabular", "time_series"],
            "min_rows": 16,
            "min_numeric_features": 1,
            "requires_target": True,
            "target_type": "numeric",
            "requires_datetime_col": True,
        },
        "params": [
            {"name": "p", "label": "AR Order (p)", "type": "int", "default": 2, "min": 0, "max": 6, "step": 1},
            {"name": "d", "label": "Differencing (d)", "type": "int", "default": 1, "min": 0, "max": 2, "step": 1},
            {"name": "q", "label": "MA Order (q)", "type": "int", "default": 1, "min": 0, "max": 6, "step": 1},
            {"name": "horizon", "label": "Forecast Horizon", "type": "int", "default": 6, "min": 1, "max": 36, "step": 1},
        ],
    },
    {
        "id": "sarima",
        "name": "SARIMA (Seasonal ARIMA)",
        "category": "time_series",
        "complexity": "Advanced",
        "summary": "Seasonal ARIMA modeling both short-term dynamics and repeating seasonal cycles.",
        "plain_guide": "Use when your time series shows strong repeating annual, quarterly, or weekly cycles.",
        "contract": {
            "modalities": ["tabular", "time_series"],
            "min_rows": 24,
            "min_numeric_features": 1,
            "requires_target": True,
            "target_type": "numeric",
            "requires_datetime_col": True,
        },
        "params": [
            {"name": "seasonal_period", "label": "Seasonal Period (s)", "type": "int", "default": 12, "min": 2, "max": 24, "step": 1},
            {"name": "horizon", "label": "Forecast Horizon", "type": "int", "default": 6, "min": 1, "max": 24, "step": 1},
        ],
    },
    {
        "id": "lag_ml_forecaster",
        "name": "Lag-Feature ML Forecaster (Gradient Boosting)",
        "category": "time_series",
        "complexity": "Intermediate",
        "summary": "Creates leak-free historical lag features and forecasts recursively using Gradient Boosting.",
        "plain_guide": "Captures non-linear temporal dynamics while strictly preventing future-to-past data leakage.",
        "contract": {
            "modalities": ["tabular", "time_series"],
            "min_rows": 18,
            "min_numeric_features": 1,
            "requires_target": True,
            "target_type": "numeric",
            "requires_datetime_col": True,
        },
        "params": [
            {"name": "n_lags", "label": "Number of Lags", "type": "int", "default": 6, "min": 2, "max": 24, "step": 1},
            {"name": "horizon", "label": "Forecast Horizon", "type": "int", "default": 6, "min": 1, "max": 24, "step": 1},
        ],
    },

    # ================= 7. STATISTICS & ECONOMETRICS (6 models) =================
    {
        "id": "descriptive_normality",
        "name": "Descriptive Statistics & Normality Suite",
        "category": "statistical_econometrics",
        "complexity": "Beginner",
        "summary": "Full distributional summary with Shapiro-Wilk normality, skewness, kurtosis, and IQR outlier counts.",
        "plain_guide": "Inspect distribution shapes and test whether your numeric columns follow a normal bell curve.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 5,
            "min_numeric_features": 1,
            "requires_target": False,
        },
        "params": [],
    },
    {
        "id": "correlation_analysis",
        "name": "Correlation Matrix & Pairwise Significance",
        "category": "statistical_econometrics",
        "complexity": "Beginner",
        "summary": "Computes Pearson and Spearman correlation matrices with two-tailed p-values.",
        "plain_guide": "Discover which numeric variables move together and which relationships are statistically significant.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 6,
            "min_numeric_features": 2,
            "requires_target": False,
        },
        "params": [
            {"name": "method", "label": "Correlation Method", "type": "select", "default": "pearson", "options": ["pearson", "spearman"]},
        ],
    },
    {
        "id": "ttest_mannwhitney",
        "name": "Two-Group Hypothesis Test (Welch T-Test & Mann-Whitney U)",
        "category": "statistical_econometrics",
        "complexity": "Beginner",
        "summary": "Compares a numeric metric across two groups with parametric and non-parametric p-values and Cohen's d.",
        "plain_guide": "Test whether two groups (e.g., Control vs Treatment) have a statistically significant difference.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 8,
            "min_numeric_features": 1,
            "requires_target": True,
            "target_type": "numeric",
            "requires_group_col": True,
        },
        "params": [
            {"name": "alpha", "label": "Significance Level (alpha)", "type": "float", "default": 0.05, "min": 0.001, "max": 0.2, "step": 0.01},
        ],
    },
    {
        "id": "anova_kruskal",
        "name": "One-Way ANOVA & Kruskal-Wallis Test",
        "category": "statistical_econometrics",
        "complexity": "Intermediate",
        "summary": "Tests mean and rank differences across two or more categorical groups with effect size (eta-squared).",
        "plain_guide": "Compare a numeric outcome across multiple categories (e.g., regions, plans, or segments).",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 10,
            "min_numeric_features": 1,
            "requires_target": True,
            "target_type": "numeric",
            "requires_group_col": True,
        },
        "params": [
            {"name": "alpha", "label": "Significance Level (alpha)", "type": "float", "default": 0.05, "min": 0.001, "max": 0.2, "step": 0.01},
        ],
    },
    {
        "id": "chi_square_test",
        "name": "Chi-Square Test of Independence",
        "category": "statistical_econometrics",
        "complexity": "Beginner",
        "summary": "Tests association between two categorical variables with contingency table and Cramér's V.",
        "plain_guide": "Check if two category columns (e.g., Plan Type and Churn Status) are statistically related.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 10,
            "requires_target": False,
            "requires_two_categoricals": True,
        },
        "params": [
            {"name": "alpha", "label": "Significance Level (alpha)", "type": "float", "default": 0.05, "min": 0.001, "max": 0.2, "step": 0.01},
        ],
    },
    {
        "id": "ols_econometrics",
        "name": "Econometric OLS Inference (p-values, VIF, AIC/BIC)",
        "category": "statistical_econometrics",
        "complexity": "Intermediate",
        "summary": "Full Statsmodels OLS regression table with standard errors, t-stats, p-values, 95% CIs, Durbin-Watson, and VIF.",
        "plain_guide": "Use for academic research and econometrics when statistical significance of coefficients matters.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 12,
            "min_numeric_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [],
    },

    # ================= 8. NLP & TEXT ANALYTICS (5 models) =================
    {
        "id": "tfidf_analysis",
        "name": "TF-IDF Keyword & Corpus Analysis",
        "category": "nlp",
        "complexity": "Beginner",
        "summary": "Extracts top weighted n-grams, vocabulary statistics, and readability indicators across documents.",
        "plain_guide": "Works directly on .txt, .docx, .pdf, or text columns in .csv/.xlsx to surface defining terms.",
        "contract": {
            "modalities": ["text", "tabular"],
            "min_rows": 3,
            "requires_target": False,
            "requires_text_col": True,
        },
        "params": [
            {"name": "top_n", "label": "Top Terms to Display", "type": "int", "default": 20, "min": 5, "max": 50, "step": 5},
        ],
    },
    {
        "id": "lda_topic_modeling",
        "name": "Topic Modeling — Latent Dirichlet Allocation (LDA)",
        "category": "nlp",
        "complexity": "Intermediate",
        "summary": "Generative probabilistic topic model discovering latent themes across a document corpus.",
        "plain_guide": "Automatically discovers hidden themes inside reports, abstracts, reviews, or .docx/.pdf files.",
        "contract": {
            "modalities": ["text", "tabular"],
            "min_rows": 5,
            "requires_target": False,
            "requires_text_col": True,
        },
        "params": [
            {"name": "n_topics", "label": "Number of Topics", "type": "int", "default": 4, "min": 2, "max": 12, "step": 1},
        ],
    },
    {
        "id": "nmf_topic_modeling",
        "name": "Topic Modeling — NMF (TF-IDF Factorization)",
        "category": "nlp",
        "complexity": "Intermediate",
        "summary": "Non-negative matrix factorization on TF-IDF vectors producing crisp, coherent topics.",
        "plain_guide": "Often generates sharper, more focused topic keywords than LDA on short documents.",
        "contract": {
            "modalities": ["text", "tabular"],
            "min_rows": 5,
            "requires_target": False,
            "requires_text_col": True,
        },
        "params": [
            {"name": "n_topics", "label": "Number of Topics", "type": "int", "default": 4, "min": 2, "max": 12, "step": 1},
        ],
    },
    {
        "id": "text_clustering",
        "name": "Text Document Clustering (TF-IDF + K-Means)",
        "category": "nlp",
        "complexity": "Beginner",
        "summary": "Groups text documents by semantic keyword similarity and summarizes each cluster's top terms.",
        "plain_guide": "Organize unlabeled feedback, articles, or paragraphs into neat topic clusters.",
        "contract": {
            "modalities": ["text", "tabular"],
            "min_rows": 6,
            "requires_target": False,
            "requires_text_col": True,
        },
        "params": [
            {"name": "n_clusters", "label": "Document Clusters", "type": "int", "default": 3, "min": 2, "max": 10, "step": 1},
        ],
    },
    {
        "id": "text_classification",
        "name": "Supervised Text Classifier (TF-IDF + Logistic Regression)",
        "category": "nlp",
        "complexity": "Intermediate",
        "summary": "Leakage-guarded TF-IDF vectorization inside a stratified classification pipeline.",
        "plain_guide": "Predict categories (sentiment, topic, spam) from a text column paired with a label column.",
        "contract": {
            "modalities": ["text", "tabular"],
            "min_rows": 12,
            "requires_target": True,
            "target_type": "categorical",
            "requires_text_col": True,
        },
        "params": [
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },

    # ================= 9. ASSOCIATION RULES (2 models) =================
    {
        "id": "apriori_rules",
        "name": "Apriori Frequent Itemsets & Association Rules",
        "category": "association_rules",
        "complexity": "Intermediate",
        "summary": "Discovers frequent item bundles and ranked association rules (Support, Confidence, Lift).",
        "plain_guide": "Ideal for market basket analysis using either binary 0/1 item columns or an item-list column.",
        "contract": {
            "modalities": ["tabular", "transactional"],
            "min_rows": 5,
            "requires_target": False,
            "requires_transaction_format": True,
        },
        "params": [
            {"name": "min_support", "label": "Min Support", "type": "float", "default": 0.15, "min": 0.02, "max": 0.8, "step": 0.02},
            {"name": "min_confidence", "label": "Min Confidence", "type": "float", "default": 0.4, "min": 0.1, "max": 0.95, "step": 0.05},
        ],
    },
    {
        "id": "fpgrowth_rules",
        "name": "FP-Growth Frequent Pattern Mining",
        "category": "association_rules",
        "complexity": "Intermediate",
        "summary": "Tree-based frequent pattern mining faster than Apriori on wide transaction catalogs.",
        "plain_guide": "Produces identical association rules to Apriori with superior speed on large catalogs.",
        "contract": {
            "modalities": ["tabular", "transactional"],
            "min_rows": 5,
            "requires_target": False,
            "requires_transaction_format": True,
        },
        "params": [
            {"name": "min_support", "label": "Min Support", "type": "float", "default": 0.15, "min": 0.02, "max": 0.8, "step": 0.02},
            {"name": "min_confidence", "label": "Min Confidence", "type": "float", "default": 0.4, "min": 0.1, "max": 0.95, "step": 0.05},
        ],
    },

    # ================= 10. SURVIVAL ANALYSIS (2 models) =================
    {
        "id": "kaplan_meier",
        "name": "Kaplan-Meier Survival Estimator",
        "category": "survival_analysis",
        "complexity": "Intermediate",
        "summary": "Non-parametric survival probability curve handling right-censored duration data.",
        "plain_guide": "Estimates survival or retention probability over time (needs a positive duration column and 0/1 event column).",
        "contract": {
            "modalities": ["tabular", "survival"],
            "min_rows": 10,
            "requires_target": False,
            "requires_survival_cols": True,
        },
        "params": [],
    },
    {
        "id": "cox_ph",
        "name": "Cox Proportional Hazards Regression",
        "category": "survival_analysis",
        "complexity": "Advanced",
        "summary": "Semi-parametric hazard ratio regression quantifying how covariates affect time-to-event risk.",
        "plain_guide": "Identifies which features accelerate or delay an event (with Concordance Index and hazard ratios).",
        "contract": {
            "modalities": ["tabular", "survival"],
            "min_rows": 15,
            "min_numeric_features": 2,
            "requires_target": False,
            "requires_survival_cols": True,
        },
        "params": [
            {"name": "penalizer", "label": "L2 Penalizer", "type": "float", "default": 0.1, "min": 0.0, "max": 2.0, "step": 0.1},
        ],
    },

    # ================= 11. AUTOML BENCHMARK ARENAS (2 workflows) =================
    {
        "id": "automl_regression",
        "name": "AutoML Regression Arena (7-Model Benchmark)",
        "category": "automl",
        "complexity": "Beginner",
        "summary": "Benchmarks Linear, Ridge, Lasso, Decision Tree, Random Forest, XGBoost, and SVR via K-Fold CV.",
        "plain_guide": "Not sure which regression model fits best? Compares 7 models safely with Leakage Guard and picks the winner.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 20,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "numeric",
        },
        "params": [
            {"name": "cv_folds", "label": "Cross-Validation Folds", "type": "int", "default": 5, "min": 3, "max": 10, "step": 1},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
    {
        "id": "automl_classification",
        "name": "AutoML Classification Arena (7-Model Benchmark)",
        "category": "automl",
        "complexity": "Beginner",
        "summary": "Benchmarks Logistic, GaussianNB, Decision Tree, Random Forest, Extra Trees, XGBoost, and SVM via Stratified CV.",
        "plain_guide": "Automatically compares 7 classifiers under Stratified Cross-Validation and selects the top performer.",
        "contract": {
            "modalities": ["tabular"],
            "min_rows": 20,
            "min_total_features": 1,
            "requires_target": True,
            "target_type": "categorical",
        },
        "params": [
            {"name": "cv_folds", "label": "Cross-Validation Folds", "type": "int", "default": 5, "min": 3, "max": 10, "step": 1},
            {"name": "test_size", "label": "Test Split Ratio", "type": "float", "default": 0.2, "min": 0.1, "max": 0.4, "step": 0.05},
        ],
    },
]

MODELS_BY_ID: Dict[str, Dict[str, Any]] = {m["id"]: m for m in MODELS}
CATEGORIES_BY_ID: Dict[str, Dict[str, Any]] = {c["id"]: c for c in MODEL_CATEGORIES}


def get_catalog_payload() -> Dict[str, Any]:
    """Return full structured catalog grouped by classification."""
    grouped = []
    for cat in MODEL_CATEGORIES:
        cat_models = [m for m in MODELS if m["category"] == cat["id"]]
        grouped.append({**cat, "model_count": len(cat_models), "models": cat_models})
    return {
        "total_categories": len(MODEL_CATEGORIES),
        "total_models": len(MODELS),
        "categories": grouped,
    }
