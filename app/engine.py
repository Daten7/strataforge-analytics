"""Complete Leakage-Guarded Execution Engine for all 62 models across 11 classifications.

Generates for every run:
- Evaluation metrics & diagnostics
- Structured chart payloads for scientific visualization
- Output dataframe (predictions, cluster labels, anomaly scores, forecasts, rules, etc.)
- Plain-English explainability & feature importances
- Kapoor & Narayanan (2023) Leakage & Reproducibility Audit
- Mitchell et al. (2019) Model Card
- Auto-generated reproducible Python script
"""

from __future__ import annotations

import datetime
import inspect
import math
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter
from lightgbm import LGBMClassifier, LGBMRegressor
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from scipy import stats as scipy_stats
from sklearn.cluster import (
    AgglomerativeClustering,
    DBSCAN,
    KMeans,
    MiniBatchKMeans,
    SpectralClustering,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import (
    PCA,
    NMF,
    FactorAnalysis,
    LatentDirichletAllocation,
    TruncatedSVD,
)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    PoissonRegressor,
    Ridge,
)
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, LocalOutlierFactor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR, OneClassSVM
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBClassifier, XGBRegressor

from app.codegen import generate_python_code
from app.models_catalog import CATEGORIES_BY_ID, MODELS_BY_ID
from app.validator import resolve_default_config, validate_model_compatibility

warnings.filterwarnings("ignore")


def _clean_num(v: Any, digits: int = 4) -> Optional[float]:
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except Exception:
        return None


def _df_preview(df: pd.DataFrame, max_rows: int = 100) -> Dict[str, Any]:
    sub = df.head(max_rows).copy()
    records = []
    for _, row in sub.iterrows():
        rec = {}
        for col in sub.columns:
            val = row[col]
            if pd.isna(val):
                rec[str(col)] = None
            elif isinstance(val, (np.floating, float)):
                rec[str(col)] = _clean_num(val, 4)
            elif isinstance(val, (np.integer, int)):
                rec[str(col)] = int(val)
            else:
                rec[str(col)] = str(val)
        records.append(rec)
    return {"columns": [str(c) for c in sub.columns], "rows": records, "total_rows": len(df)}


def _build_preprocessor(
    X: pd.DataFrame,
    scale_numeric: bool = True,
    non_negative_scale: bool = False,
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    transformers = []
    if num_cols:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if non_negative_scale:
            steps.append(("scaler", MinMaxScaler()))
        elif scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), num_cols))
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    return ct, num_cols, cat_cols


def _extract_feature_importance(pipe: Pipeline, raw_features: List[str]) -> List[Dict[str, Any]]:
    """Extract normalized feature importances or absolute coefficients from a fitted Pipeline."""
    try:
        pre = pipe.named_steps.get("pre")
        est = pipe.named_steps.get("model")
        if pre is not None and hasattr(pre, "get_feature_names_out"):
            names = [str(n).replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]
        else:
            names = list(raw_features)

        scores = None
        kind = "importance"
        if hasattr(est, "feature_importances_"):
            scores = np.asarray(est.feature_importances_, dtype=float)
            kind = "tree_importance"
        elif hasattr(est, "coef_"):
            coef = np.asarray(est.coef_, dtype=float)
            if coef.ndim > 1:
                scores = np.mean(np.abs(coef), axis=0)
            else:
                scores = np.abs(coef)
            kind = "abs_coefficient"

        if scores is None or len(scores) != len(names):
            return []

        total = float(np.sum(np.abs(scores)))
        items = []
        for n, s in zip(names, scores):
            items.append({
                "feature": n,
                "importance": _clean_num(s, 5) or 0.0,
                "relative_pct": round(float(abs(s) / total * 100.0), 2) if total > 0 else 0.0,
                "kind": kind,
            })
        items.sort(key=lambda x: abs(x["importance"]), reverse=True)
        return items[:15]
    except Exception:
        return []


def _build_model_card(
    model_meta: Dict[str, Any],
    filename: str,
    profile: Dict[str, Any],
    metrics: Dict[str, Any],
    params: Dict[str, Any],
    leakage_audit: Dict[str, Any],
    interpretation: str,
) -> Dict[str, Any]:
    """Generate standardized Mitchell et al. (ACM FAT* 2019) Model Card."""
    cat = CATEGORIES_BY_ID[model_meta["category"]]
    return {
        "standard": "Model Cards for Model Reporting (Mitchell et al., ACM FAT* 2019)",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "model_details": {
            "model_name": model_meta["name"],
            "model_id": model_meta["id"],
            "classification": cat["name"],
            "complexity_tier": model_meta["complexity"],
            "hyperparameters": params,
        },
        "intended_use": {
            "primary_use": model_meta["plain_guide"],
            "out_of_scope": "Not certified for unsupervised autonomous high-stakes medical, legal, credit, or safety-critical decisions without domain validation.",
        },
        "training_and_evaluation_data": {
            "source_filename": filename,
            "rows": profile["n_rows"],
            "columns": profile["n_cols"],
            "data_readiness_score": profile["readiness_score"],
            "overall_missing_pct": profile["overall_missing_pct"],
            "duplicate_rows": profile["duplicate_rows"],
        },
        "quantitative_metrics": metrics,
        "leakage_and_reproducibility_audit": leakage_audit,
        "ethical_considerations": {
            "pii_columns_flagged": [p["column"] for p in profile.get("pii_findings", [])],
            "fairness_note": "Verify subgroup performance across demographic variables before operational deployment.",
        },
        "caveats_and_recommendations": [
            interpretation,
            "Re-validate on fresh out-of-time or external holdout data before production use.",
        ],
    }


def _auto_select_features(df: pd.DataFrame, profile: Dict[str, Any], exclude: List[str], numeric_only: bool = False) -> List[str]:
    excl = set(exclude) | set(profile["constant_cols"]) | set(profile["id_like_cols"])
    if numeric_only:
        cols = [c for c in profile["numeric_cols"] if c not in excl]
        if not cols:
            cols = [c for c in profile["numeric_cols"] if c not in set(exclude)]
        return cols
    cols = [c for c in df.columns if c not in excl and c not in profile["datetime_cols"]]
    if not cols:
        cols = [c for c in df.columns if c not in set(exclude)]
    return cols


def _resolve_supervised_features(
    df: pd.DataFrame,
    profile: Dict[str, Any],
    tcol: str,
    requested: Optional[List[str]],
) -> List[str]:
    """Return deduplicated valid predictor columns strictly excluding the target column."""
    if requested:
        seen: set[str] = set()
        cleaned: List[str] = []
        for c in requested:
            if c in df.columns and c != tcol and c not in seen:
                seen.add(c)
                cleaned.append(c)
        if cleaned:
            return cleaned
    fallback = _auto_select_features(df, profile, [tcol])
    if not fallback:
        raise ValueError(f"No valid predictor features remain after excluding target column '{tcol}'.")
    return fallback


def _seed_kwarg(func: Any, seed: int) -> Dict[str, Any]:
    """Seed argument for statsmodels: newer versions take `rng`, older ones `random_state`."""
    if "rng" in inspect.signature(func).parameters:
        return {"rng": np.random.default_rng(seed)}
    return {"random_state": np.random.RandomState(seed)}


def _logreg_strength(C: float) -> Dict[str, Any]:
    """Regularization for LogisticRegression: scikit-learn >= 1.10 takes alpha = 1/C, older versions take C."""
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return {"alpha": 1.0 / C}
    return {"C": C}


def _svm_classifier(C: float, y_train: np.ndarray) -> Any:
    """RBF SVM with Platt-scaled probabilities (replaces the deprecated SVC(probability=True)).

    Calibration needs every class in every fold, so the fold count follows the smallest
    class; with a single-row class, a plain SVC is used and no probabilities are reported.
    """
    folds = min(5, int(pd.Series(y_train).value_counts().min()))
    if folds < 2:
        return SVC(C=C, random_state=42)
    return CalibratedClassifierCV(SVC(C=C, random_state=42), method="sigmoid", cv=folds, ensemble=False)


def resolve_params(model_meta: Dict[str, Any], user_params: Dict[str, Any]) -> Dict[str, Any]:
    """Fill defaults and enforce the catalog's type, range and option constraints.

    The UI limits these too, but the API is reachable directly, and an unbounded
    value (e.g. 10 million trees) would tie up the server.
    """
    resolved: Dict[str, Any] = {}
    for pspec in model_meta.get("params", []):
        pname = pspec["name"]
        label = pspec.get("label", pname)
        raw_val = user_params.get(pname, pspec["default"])
        ptype = pspec["type"]
        if ptype in ("int", "float"):
            if isinstance(raw_val, bool):
                raise ValueError(f"Parameter '{label}' must be a number.")
            try:
                num = float(raw_val)
            except (TypeError, ValueError):
                raise ValueError(f"Parameter '{label}' must be a number; got {raw_val!r}.") from None
            if not math.isfinite(num):
                raise ValueError(f"Parameter '{label}' must be a finite number.")
            if ptype == "int":
                if num != int(num):
                    raise ValueError(f"Parameter '{label}' must be a whole number; got {raw_val!r}.")
                num = int(num)
            lo, hi = pspec.get("min"), pspec.get("max")
            if (lo is not None and num < lo) or (hi is not None and num > hi):
                raise ValueError(f"Parameter '{label}' must be between {lo} and {hi}; got {raw_val!r}.")
            resolved[pname] = num
        elif ptype == "select":
            if raw_val not in pspec.get("options", []):
                raise ValueError(f"Parameter '{label}' must be one of {pspec.get('options')}; got {raw_val!r}.")
            resolved[pname] = raw_val
        else:
            resolved[pname] = raw_val
    return resolved


def _make_regressor(model_id: str, params: Dict[str, Any], n_train: int) -> Any:
    """The untrained estimator of a regression model. Mirrored by codegen.REGRESSORS."""
    if model_id == "linear_regression":
        est = LinearRegression()
    elif model_id == "ridge_regression":
        est = Ridge(alpha=params["alpha"])
    elif model_id == "lasso_regression":
        est = Lasso(alpha=params["alpha"], max_iter=5000)
    elif model_id == "elasticnet_regression":
        est = ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"], max_iter=5000)
    elif model_id == "polynomial_regression":
        est = Pipeline([
            ("poly", PolynomialFeatures(degree=params["degree"], include_bias=False)),
            ("ridge", Ridge(alpha=params["alpha"])),
        ])
    elif model_id == "decision_tree_regressor":
        est = DecisionTreeRegressor(max_depth=params["max_depth"], random_state=42)
    elif model_id == "random_forest_regressor":
        md = params["max_depth"] or None
        est = RandomForestRegressor(n_estimators=params["n_estimators"], max_depth=md, random_state=42, n_jobs=-1)
    elif model_id == "xgboost_regressor":
        est = XGBRegressor(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            random_state=42,
            verbosity=0,
        )
    elif model_id == "lightgbm_regressor":
        est = LGBMRegressor(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            random_state=42,
            verbose=-1,
        )
    elif model_id == "svr_regressor":
        est = SVR(C=params["C"])
    elif model_id == "knn_regressor":
        k = min(params["n_neighbors"], max(1, n_train - 1))
        est = KNeighborsRegressor(n_neighbors=k)
    elif model_id == "mlp_regressor":
        hu = params["hidden_units"]
        est = MLPRegressor(hidden_layer_sizes=(hu, max(8, hu // 2)), max_iter=params["max_iter"], random_state=42)
    elif model_id == "poisson_regressor":
        est = PoissonRegressor(alpha=params["alpha"], max_iter=1000)
    else:
        raise ValueError(f"Unsupported regression model {model_id}")
    return est


def _make_classifier(model_id: str, params: Dict[str, Any], n_train: int, y_train: np.ndarray) -> Any:
    """The untrained estimator of a classification model. Mirrored by codegen.CLASSIFIERS."""
    if model_id == "logistic_regression":
        est = LogisticRegression(max_iter=1000, random_state=42, **_logreg_strength(params["C"]))
    elif model_id == "lda_classifier":
        est = LinearDiscriminantAnalysis()
    elif model_id == "gaussian_nb":
        est = GaussianNB()
    elif model_id == "multinomial_nb":
        est = MultinomialNB(alpha=params["alpha"])
    elif model_id == "decision_tree_classifier":
        est = DecisionTreeClassifier(max_depth=params["max_depth"], random_state=42)
    elif model_id == "random_forest_classifier":
        md = params["max_depth"] or None
        est = RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=md, random_state=42, n_jobs=-1)
    elif model_id == "extra_trees_classifier":
        est = ExtraTreesClassifier(n_estimators=params["n_estimators"], random_state=42, n_jobs=-1)
    elif model_id == "xgboost_classifier":
        est = XGBClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            random_state=42,
            eval_metric="logloss",
            verbosity=0,
        )
    elif model_id == "lightgbm_classifier":
        est = LGBMClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            random_state=42,
            verbose=-1,
        )
    elif model_id == "svm_classifier":
        est = _svm_classifier(params["C"], y_train)
    elif model_id == "knn_classifier":
        k = min(params["n_neighbors"], max(1, n_train - 1))
        est = KNeighborsClassifier(n_neighbors=k)
    elif model_id == "mlp_classifier":
        hu = params["hidden_units"]
        est = MLPClassifier(hidden_layer_sizes=(hu, max(8, hu // 2)), max_iter=params["max_iter"], random_state=42)
    else:
        raise ValueError(f"Unsupported classification model {model_id}")
    return est


# ---------------------------------------------------------------------------
# Hyperparameter search
# ---------------------------------------------------------------------------

TUNE_MAX_TRIALS = 50
TUNE_SECONDS = 45.0
# Strengths and rates matter by order of magnitude, so they are drawn on a log scale
_LOG_SCALE_PARAMS = {"alpha", "C", "learning_rate"}
# Not searched: the split must stay fixed, and more epochs only cost time
_NOT_TUNED_PARAMS = {"test_size", "max_iter"}


def tunable_params(model_meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The catalog parameters a search varies (empty: the model cannot be tuned)."""
    if model_meta["category"] not in ("regression", "classification"):
        return []
    return [p for p in model_meta.get("params", []) if p["type"] in ("int", "float") and p["name"] not in _NOT_TUNED_PARAMS]


def _draw_param(spec: Dict[str, Any], rng: np.random.Generator) -> Any:
    lo, hi = spec["min"], spec["max"]
    if spec["type"] == "int":
        return int(lo + spec["step"] * rng.integers(0, (hi - lo) // spec["step"] + 1))
    if spec["name"] in _LOG_SCALE_PARAMS:
        low = max(lo, hi / 1e5)
        value = math.exp(rng.uniform(math.log(low), math.log(hi)))
    else:
        value = rng.uniform(lo, hi)
    return min(hi, max(lo, float(f"{value:.4g}")))


def _tune(
    model_meta: Dict[str, Any], params: Dict[str, Any], X_train: pd.DataFrame, y_train: Any, trials: int
) -> Dict[str, Any]:
    """Random search with cross-validation on the training rows only.

    The first trial is always the settings the user entered, so the outcome is never
    worse than those in cross-validation. Stops early after TUNE_SECONDS.
    """
    model_id = model_meta["id"]
    specs = tunable_params(model_meta)
    if not specs:
        raise ValueError(f"{model_meta['name']} has no settings to tune.")
    regression = model_meta["category"] == "regression"
    if regression:
        folds = min(5, max(2, len(X_train) // 5))
        cv: Any = KFold(n_splits=folds, shuffle=True, random_state=42)
        scoring, metric = "r2", "CV R²"
    else:
        folds = min(5, max(2, int(pd.Series(y_train).value_counts().min())))
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        scoring, metric = "f1_weighted", "CV F1"
    fold_rows = len(X_train) - math.ceil(len(X_train) / folds)

    def score(candidate: Dict[str, Any]) -> Optional[float]:
        if regression:
            est = _make_regressor(model_id, candidate, fold_rows)
        elif model_id == "svm_classifier":
            # The probability calibration around the SVM does not affect which C is best
            est = SVC(C=candidate["C"], random_state=42)
        else:
            est = _make_classifier(model_id, candidate, fold_rows, y_train)
        pre, _, _ = _build_preprocessor(X_train, non_negative_scale=model_id == "multinomial_nb")
        pipe = Pipeline([("pre", pre), ("model", est)])
        value = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring, error_score=np.nan)))
        return value if math.isfinite(value) else None

    rng = np.random.default_rng(42)
    deadline = time.perf_counter() + TUNE_SECONDS
    tried: List[Tuple[Dict[str, Any], Optional[float]]] = []
    seen = set()
    candidate = dict(params)
    stopped_early = False
    for _ in range(trials * 10):  # small search spaces repeat themselves; give up after a while
        key = tuple(candidate[sp["name"]] for sp in specs)
        if key not in seen:
            seen.add(key)
            try:
                tried.append((candidate, score(candidate)))
            except ValueError:  # every fold failed, e.g. a class missing from a fold
                tried.append((candidate, None))
            if len(tried) >= trials:
                break
            if time.perf_counter() > deadline:
                stopped_early = True
                break
        candidate = {**params, **{sp["name"]: _draw_param(sp, rng) for sp in specs}}

    scored = [t for t in tried if t[1] is not None]
    if not scored:
        raise ValueError("Tuning needs more rows: cross-validation failed for every setting (often a class with too few rows).")
    best_params, best_score = max(scored, key=lambda t: t[1])  # the earliest wins a tie
    ranked = sorted(scored, key=lambda t: -t[1])
    return {
        "metric": metric,
        "folds": folds,
        "trials": len(tried),
        "trials_requested": trials,
        "stopped_early": stopped_early,
        "initial_score": _clean_num(tried[0][1]) if tried[0][1] is not None else None,
        "best_score": _clean_num(best_score),
        "best_params": best_params,
        "tuned": [sp["name"] for sp in specs],
        "leaderboard": [
            {"rank": i + 1, metric: _clean_num(sc), **{sp["label"]: c[sp["name"]] for sp in specs}}
            for i, (c, sc) in enumerate(ranked)
        ],
    }


def run_model(
    df: pd.DataFrame,
    filename: str,
    profile: Dict[str, Any],
    model_id: str,
    config: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
    source: Optional[Dict[str, Any]] = None,
    tune_trials: int = 0,
    artifacts: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Validate and execute any of the 62 models, returning (result_dict, output_dataframe).

    ``source`` describes how the dataset was read (extension, sheet/table, read
    options) so the generated Python script can reload it the same way.

    ``tune_trials`` > 0 first searches for better hyperparameters (regression and
    classification models). ``artifacts``, if given, receives the fitted pipeline of
    supervised models so it can be offered for download.
    """
    t0 = time.perf_counter()
    cfg = dict(config or {})
    user_params = dict(params or {})

    if model_id not in MODELS_BY_ID:
        raise ValueError(f"Unknown model_id '{model_id}'.")

    model_meta = MODELS_BY_ID[model_id]
    cat_id = model_meta["category"]

    resolved_params = resolve_params(model_meta, user_params)

    # Fill sensible defaults for required columns if not explicitly provided
    # (shared with the validator so eligibility and execution always agree)
    cfg = resolve_default_config(df, profile, model_id, cfg)

    # Strict pre-execution contract validation
    compat = validate_model_compatibility(df, profile, model_id, cfg)
    if not compat["compatible"]:
        raise ValueError("Model validation failed: " + " | ".join(compat["reasons"]))

    metrics: Dict[str, Any] = {}
    charts: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []
    feature_importance: List[Dict[str, Any]] = []
    interpretation = ""
    out_df = df.copy()
    leakage_steps: List[str] = []
    tuning: Optional[Dict[str, Any]] = None
    if tune_trials and not tunable_params(model_meta):
        raise ValueError(f"{model_meta['name']} has no settings to tune.")

    # =========================================================================
    # 1. REGRESSION
    # =========================================================================
    if cat_id == "regression":
        tcol = cfg["target_col"]
        fcols = _resolve_supervised_features(df, profile, tcol, cfg.get("feature_cols"))
        cfg["feature_cols"] = fcols
        work = df[fcols + [tcol]].dropna(subset=[tcol]).copy()
        X, y = work[fcols], work[tcol].astype(float)
        test_size = float(resolved_params.get("test_size", 0.2))
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        if tune_trials:
            tuning = _tune(model_meta, resolved_params, X_train, y_train, tune_trials)
            resolved_params = tuning["best_params"]
        pre, _, _ = _build_preprocessor(X_train, scale_numeric=True)

        est = _make_regressor(model_id, resolved_params, len(X_train))
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(X_train, y_train)
        y_pred_test = pipe.predict(X_test)
        y_pred_train = pipe.predict(X_train)
        y_pred_all = pipe.predict(X)
        if artifacts is not None:
            artifacts.update(pipeline=pipe, features=fcols, target=tcol, sample=X, classes=None)

        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
        mae = float(mean_absolute_error(y_test, y_pred_test))
        r2 = float(r2_score(y_test, y_pred_test))
        r2_train = float(r2_score(y_train, y_pred_train))

        metrics = {
            "Test R²": _clean_num(r2),
            "Train R²": _clean_num(r2_train),
            "Test RMSE": _clean_num(rmse),
            "Test MAE": _clean_num(mae),
            "Train Samples": len(X_train),
            "Test Samples": len(X_test),
        }
        feature_importance = _extract_feature_importance(pipe, fcols)

        out_df = work.copy()
        out_df["predicted_" + tcol] = np.round(y_pred_all, 4)
        out_df["residual"] = np.round(y.values - y_pred_all, 4)

        sample_idx = np.arange(min(len(y_test), 250))
        residuals = (y_test.values - y_pred_test)
        charts = [
            {
                "type": "scatter_diagonal",
                "title": f"Actual vs. Predicted ({tcol}) — Holdout Test Set",
                "x_label": "Actual Value",
                "y_label": "Predicted Value",
                "points": [
                    {"x": _clean_num(y_test.values[i]), "y": _clean_num(y_pred_test[i])}
                    for i in sample_idx
                ],
            },
            {
                "type": "scatter_zero",
                "title": "Residuals vs. Predicted Values",
                "x_label": "Predicted Value",
                "y_label": "Residual (Actual - Predicted)",
                "points": [
                    {"x": _clean_num(y_pred_test[i]), "y": _clean_num(residuals[i])}
                    for i in sample_idx
                ],
            },
        ]
        if feature_importance:
            charts.append({
                "type": "barh",
                "title": "Top Feature Drivers (Relative Importance / |Coefficient|)",
                "labels": [fi["feature"] for fi in feature_importance[:10]],
                "values": [fi["relative_pct"] for fi in feature_importance[:10]],
                "unit": "%",
            })

        gap = r2_train - r2
        overfit_note = " Note: Train R² exceeds Test R² noticeably — consider stronger regularization or fewer features." if gap > 0.18 else " Train and test R² track closely, indicating healthy generalization."
        interpretation = (
            f"{model_meta['name']} explained {round(r2 * 100, 1)}% of the variance in '{tcol}' on unseen test records "
            f"(RMSE = {_clean_num(rmse, 2)}, MAE = {_clean_num(mae, 2)}).{overfit_note}"
        )
        leakage_steps = [
            f"Train/test split ({int((1 - test_size)*100)}%/{int(test_size*100)}%) performed BEFORE imputation, encoding, and scaling.",
            "SimpleImputer, StandardScaler, and OneHotEncoder fitted strictly on training partition.",
        ]

    # =========================================================================
    # 2. CLASSIFICATION
    # =========================================================================
    elif cat_id == "classification":
        tcol = cfg["target_col"]
        fcols = _resolve_supervised_features(df, profile, tcol, cfg.get("feature_cols"))
        cfg["feature_cols"] = fcols
        work = df[fcols + [tcol]].dropna(subset=[tcol]).copy()
        X = work[fcols]
        y_raw = work[tcol].astype(str)

        le = LabelEncoder()
        y = le.fit_transform(y_raw)
        class_names = [str(c) for c in le.classes_]
        test_size = float(resolved_params.get("test_size", 0.2))

        strat = y if pd.Series(y).value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=strat)

        if tune_trials:
            tuning = _tune(model_meta, resolved_params, X_train, y_train, tune_trials)
            resolved_params = tuning["best_params"]
        non_neg = model_id == "multinomial_nb"
        pre, _, _ = _build_preprocessor(X_train, scale_numeric=not non_neg, non_negative_scale=non_neg)

        est = _make_classifier(model_id, resolved_params, len(X_train), y_train)
        pipe = Pipeline([("pre", pre), ("model", est)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_pred_all = pipe.predict(X)
        if artifacts is not None:
            artifacts.update(pipeline=pipe, features=fcols, target=tcol, sample=X, classes=class_names)

        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))

        metrics = {
            "Test Accuracy": _clean_num(acc),
            "Weighted F1": _clean_num(f1),
            "Weighted Precision": _clean_num(prec),
            "Weighted Recall": _clean_num(rec),
            "Classes": len(class_names),
            "Test Samples": len(X_test),
        }

        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_names))))
        charts = [
            {
                "type": "confusion_matrix",
                "title": "Holdout Confusion Matrix",
                "labels": class_names,
                "matrix": cm.tolist(),
            }
        ]

        out_df = work.copy()
        out_df["predicted_" + tcol] = le.inverse_transform(y_pred_all)

        if hasattr(pipe, "predict_proba"):
            try:
                probs_test = pipe.predict_proba(X_test)
                probs_all = pipe.predict_proba(X)
                out_df["prediction_confidence"] = np.round(np.max(probs_all, axis=1), 4)
                if len(class_names) == 2 and len(np.unique(y_test)) == 2:
                    auc = float(roc_auc_score(y_test, probs_test[:, 1]))
                    metrics["ROC-AUC"] = _clean_num(auc)
                    fpr, tpr, _ = roc_curve(y_test, probs_test[:, 1])
                    step = max(1, len(fpr) // 60)
                    charts.append({
                        "type": "roc",
                        "title": f"ROC Curve (AUC = {_clean_num(auc, 3)})",
                        "auc": _clean_num(auc, 3),
                        "points": [{"x": _clean_num(fpr[i], 4), "y": _clean_num(tpr[i], 4)} for i in range(0, len(fpr), step)]
                        + [{"x": 1.0, "y": 1.0}],
                    })
            except Exception:
                pass

        feature_importance = _extract_feature_importance(pipe, fcols)
        if feature_importance:
            charts.append({
                "type": "barh",
                "title": "Top Predictive Features",
                "labels": [fi["feature"] for fi in feature_importance[:10]],
                "values": [fi["relative_pct"] for fi in feature_importance[:10]],
                "unit": "%",
            })

        crep = classification_report(y_test, y_pred, labels=list(range(len(class_names))), target_names=class_names, output_dict=True, zero_division=0)
        class_rows = [
            {
                "class": cname,
                "precision": _clean_num(crep[cname]["precision"], 3),
                "recall": _clean_num(crep[cname]["recall"], 3),
                "f1_score": _clean_num(crep[cname]["f1-score"], 3),
                "support": int(crep[cname]["support"]),
            }
            for cname in class_names
        ]
        tables.append({"title": "Per-Class Classification Report", "columns": ["class", "precision", "recall", "f1_score", "support"], "rows": class_rows})

        interpretation = (
            f"{model_meta['name']} achieved {round(acc * 100, 1)}% accuracy and {round(f1 * 100, 1)}% weighted F1 "
            f"predicting '{tcol}' across {len(class_names)} classes on held-out test observations."
        )
        leakage_steps = [
            (
                f"Stratified train/test split ({int((1 - test_size)*100)}%/{int(test_size*100)}%) performed before preprocessing."
                if strat is not None
                else f"Random (non-stratified) train/test split ({int((1 - test_size)*100)}%/{int(test_size*100)}%) performed before "
                "preprocessing: a class has only one row, so class proportions could not be preserved."
            ),
            "All imputation, scaling, and categorical encoding fitted strictly inside training fold.",
        ]

    # =========================================================================
    # 3. CLUSTERING
    # =========================================================================
    elif cat_id == "clustering":
        fcols = cfg.get("feature_cols") or _auto_select_features(df, profile, [], numeric_only=True)
        fcols = [c for c in fcols if c in profile["numeric_cols"]]
        cfg["feature_cols"] = fcols
        X_raw = df[fcols].copy()
        X_imp = SimpleImputer(strategy="median").fit_transform(X_raw)
        X_scaled = StandardScaler().fit_transform(X_imp)

        k = min(resolved_params.get("n_clusters", 3), max(2, len(df) - 1))
        if model_id == "kmeans_clustering":
            est = KMeans(n_clusters=k, random_state=42, n_init="auto")
            labels = est.fit_predict(X_scaled)
        elif model_id == "minibatch_kmeans":
            est = MiniBatchKMeans(n_clusters=k, random_state=42, n_init="auto")
            labels = est.fit_predict(X_scaled)
        elif model_id == "agglomerative_clustering":
            est = AgglomerativeClustering(n_clusters=k)
            labels = est.fit_predict(X_scaled)
        elif model_id == "dbscan_clustering":
            est = DBSCAN(eps=resolved_params["eps"], min_samples=min(resolved_params["min_samples"], max(2, len(df) // 3)))
            labels = est.fit_predict(X_scaled)
        elif model_id == "gmm_clustering":
            est = GaussianMixture(n_components=k, random_state=42)
            labels = est.fit_predict(X_scaled)
        elif model_id == "spectral_clustering":
            est = SpectralClustering(n_clusters=k, random_state=42, affinity="nearest_neighbors", n_neighbors=min(10, len(df) - 1))
            labels = est.fit_predict(X_scaled)
        else:
            raise ValueError(f"Unsupported clustering model {model_id}")

        unique_labels = sorted(set(int(x) for x in labels))
        n_found = len([u for u in unique_labels if u != -1])
        noise_count = int(np.sum(labels == -1))

        metrics = {
            "Clusters Found": n_found,
            "Noise / Unassigned Points": noise_count,
            "Observations": len(df),
            "Numeric Features Used": len(fcols),
        }
        if len(unique_labels) >= 2 and len(unique_labels) < len(df):
            metrics["Silhouette Score"] = _clean_num(silhouette_score(X_scaled, labels))
            metrics["Calinski-Harabasz"] = _clean_num(calinski_harabasz_score(X_scaled, labels), 2)
            metrics["Davies-Bouldin"] = _clean_num(davies_bouldin_score(X_scaled, labels))
        if model_id == "gmm_clustering":
            metrics["AIC"] = _clean_num(est.aic(X_scaled), 2)
            metrics["BIC"] = _clean_num(est.bic(X_scaled), 2)

        # 2D PCA projection for clean visualization
        pca_2d = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
        out_df = df.copy()
        out_df["cluster_id"] = labels
        out_df["pca_x"] = np.round(pca_2d[:, 0], 4)
        out_df["pca_y"] = np.round(pca_2d[:, 1], 4)

        counts = pd.Series(labels).value_counts().sort_index()
        charts = [
            {
                "type": "scatter_grouped",
                "title": "Cluster Map (2D PCA Projection)",
                "x_label": "Principal Component 1",
                "y_label": "Principal Component 2",
                "points": [
                    {
                        "x": _clean_num(pca_2d[i, 0], 4),
                        "y": _clean_num(pca_2d[i, 1], 4),
                        "group": "Noise (-1)" if int(labels[i]) == -1 else f"Cluster {int(labels[i])}",
                    }
                    for i in range(min(len(df), 350))
                ],
            },
            {
                "type": "bar",
                "title": "Observations per Cluster",
                "labels": ["Noise (-1)" if int(idx) == -1 else f"Cluster {int(idx)}" for idx in counts.index],
                "values": [int(v) for v in counts.values],
            },
        ]

        # Cluster centroid profile table
        prof_df = pd.DataFrame(X_imp, columns=fcols)
        prof_df["cluster"] = labels
        means = prof_df.groupby("cluster")[fcols[:8]].mean().round(3).reset_index()
        tables.append({
            "title": "Cluster Feature Means Profile",
            "columns": [str(c) for c in means.columns],
            "rows": means.to_dict(orient="records"),
        })

        sil = metrics.get("Silhouette Score")
        sil_txt = f" Silhouette score = {sil} (closer to 1.0 means tighter, better-separated segments)." if sil is not None else ""
        interpretation = f"{model_meta['name']} segmented {len(df):,} observations into {n_found} distinct cluster(s) using {len(fcols)} standardized features.{sil_txt}"
        leakage_steps = ["Unsupervised workflow: features imputed with median and Z-score standardized prior to distance computation."]

    # =========================================================================
    # 4. DIMENSIONALITY REDUCTION
    # =========================================================================
    elif cat_id == "dimensionality_reduction":
        fcols = cfg.get("feature_cols") or _auto_select_features(df, profile, [], numeric_only=True)
        fcols = [c for c in fcols if c in profile["numeric_cols"]]
        cfg["feature_cols"] = fcols
        X_imp = SimpleImputer(strategy="median").fit_transform(df[fcols])

        max_comp = min(len(fcols), len(df) - 1)
        n_comp = min(resolved_params.get("n_components", 2), max_comp)
        if model_id == "tsne":
            n_comp = 2

        if model_id == "nmf_reduction":
            X_in = np.clip(X_imp, 0, None)
            est = NMF(n_components=n_comp, random_state=42, max_iter=500)
            emb = est.fit_transform(X_in)
            metrics = {
                "Components": n_comp,
                "Reconstruction Error (Frobenius)": _clean_num(est.reconstruction_err_, 4),
                "Input Features": len(fcols),
            }
        else:
            X_scaled = StandardScaler().fit_transform(X_imp)
            if model_id == "pca":
                est = PCA(n_components=n_comp, random_state=42)
                emb = est.fit_transform(X_scaled)
                evr = est.explained_variance_ratio_
                metrics = {
                    "Components": n_comp,
                    "Total Variance Explained (%)": _clean_num(float(np.sum(evr) * 100.0), 2),
                    "PC1 Variance (%)": _clean_num(float(evr[0] * 100.0), 2),
                    "Input Features": len(fcols),
                }
                charts.append({
                    "type": "bar",
                    "title": "Scree Plot — Variance Explained per Component (%)",
                    "labels": [f"PC{i+1}" for i in range(len(evr))],
                    "values": [round(float(v * 100.0), 2) for v in evr],
                })
            elif model_id == "truncated_svd":
                est = TruncatedSVD(n_components=n_comp, random_state=42)
                emb = est.fit_transform(X_scaled)
                evr = est.explained_variance_ratio_
                metrics = {
                    "Components": n_comp,
                    "Total Variance Explained (%)": _clean_num(float(np.sum(evr) * 100.0), 2),
                    "Input Features": len(fcols),
                }
                charts.append({
                    "type": "bar",
                    "title": "Explained Variance Ratio per SVD Component (%)",
                    "labels": [f"SVD{i+1}" for i in range(len(evr))],
                    "values": [round(float(v * 100.0), 2) for v in evr],
                })
            elif model_id == "tsne":
                perp = min(resolved_params["perplexity"], max(3.0, (len(df) - 1) / 3.0))
                est = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto")
                emb = est.fit_transform(X_scaled)
                metrics = {"Embedding Dimensions": 2, "Perplexity Used": _clean_num(perp, 1), "KL Divergence": _clean_num(est.kl_divergence_, 4)}
            elif model_id == "factor_analysis":
                est = FactorAnalysis(n_components=n_comp, random_state=42)
                emb = est.fit_transform(X_scaled)
                metrics = {"Latent Factors": n_comp, "Log-Likelihood": _clean_num(est.score(X_scaled), 3), "Input Features": len(fcols)}
            else:
                raise ValueError(f"Unsupported dim reduction model {model_id}")

        out_df = df.copy()
        for i in range(emb.shape[1]):
            out_df[f"component_{i+1}"] = np.round(emb[:, i], 5)

        charts.insert(0, {
            "type": "scatter_zero",
            "title": f"{model_meta['name']} — 2D Latent Embedding",
            "x_label": "Component 1",
            "y_label": "Component 2",
            "points": [{"x": _clean_num(emb[i, 0], 4), "y": _clean_num(emb[i, 1], 4)} for i in range(min(len(df), 350))],
        })

        interpretation = f"Compressed {len(fcols)} numeric features into {emb.shape[1]} lower-dimensional representation(s) across {len(df):,} observations."
        leakage_steps = ["Unsupervised projection: standardized numeric matrix without using target labels."]

    # =========================================================================
    # 5. ANOMALY DETECTION
    # =========================================================================
    elif cat_id == "anomaly_detection":
        fcols = cfg.get("feature_cols") or _auto_select_features(df, profile, [], numeric_only=True)
        fcols = [c for c in fcols if c in profile["numeric_cols"]]
        cfg["feature_cols"] = fcols
        X_imp = SimpleImputer(strategy="median").fit_transform(df[fcols])
        X_scaled = StandardScaler().fit_transform(X_imp)

        if model_id == "isolation_forest":
            est = IsolationForest(contamination=resolved_params["contamination"], random_state=42)
            preds = est.fit_predict(X_scaled)
            scores = -est.score_samples(X_scaled)
        elif model_id == "local_outlier_factor":
            nn = min(resolved_params["n_neighbors"], max(2, len(df) - 1))
            est = LocalOutlierFactor(n_neighbors=nn, contamination=resolved_params["contamination"])
            preds = est.fit_predict(X_scaled)
            scores = -est.negative_outlier_factor_
        elif model_id == "one_class_svm":
            est = OneClassSVM(nu=resolved_params["nu"], kernel="rbf", gamma="scale")
            preds = est.fit_predict(X_scaled)
            scores = -est.decision_function(X_scaled)
        elif model_id == "elliptic_envelope":
            est = EllipticEnvelope(contamination=resolved_params["contamination"], random_state=42)
            preds = est.fit_predict(X_scaled)
            scores = -est.decision_function(X_scaled)
        else:
            raise ValueError(f"Unsupported anomaly model {model_id}")

        is_anom = preds == -1
        n_anom = int(np.sum(is_anom))
        pct_anom = round(n_anom / max(len(df), 1) * 100.0, 2)

        metrics = {
            "Anomalies Flagged": n_anom,
            "Anomaly Rate (%)": pct_anom,
            "Normal Observations": int(len(df) - n_anom),
            "Mean Anomaly Score": _clean_num(float(np.mean(scores)), 4),
            "Max Anomaly Score": _clean_num(float(np.max(scores)), 4),
        }

        out_df = df.copy()
        out_df["anomaly_flag"] = np.where(is_anom, "Anomaly", "Normal")
        out_df["anomaly_score"] = np.round(scores, 4)

        if X_scaled.shape[1] >= 2:
            proj = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
            px, py = proj[:, 0], proj[:, 1]
            xlab, ylab = "PCA Component 1", "PCA Component 2"
        else:
            px, py = np.arange(len(df)), X_scaled[:, 0]
            xlab, ylab = "Row Index", fcols[0]

        charts = [
            {
                "type": "scatter_grouped",
                "title": "Detected Anomalies vs. Normal Observations",
                "x_label": xlab,
                "y_label": ylab,
                "points": [
                    {"x": _clean_num(px[i], 4), "y": _clean_num(py[i], 4), "group": "Anomaly" if is_anom[i] else "Normal"}
                    for i in range(min(len(df), 350))
                ],
            }
        ]

        top_anoms = out_df[out_df["anomaly_flag"] == "Anomaly"].sort_values("anomaly_score", ascending=False).head(15)
        tables.append({
            "title": "Top Flagged Anomalous Records",
            "columns": [str(c) for c in top_anoms.columns[:8]],
            "rows": _df_preview(top_anoms[top_anoms.columns[:8]], 15)["rows"],
        })

        interpretation = f"{model_meta['name']} flagged {n_anom} anomalous record(s) ({pct_anom}% of dataset) based on multivariate density/isolation scoring."
        leakage_steps = ["Unsupervised outlier detection fitted on standardized features without ground-truth labels."]

    # =========================================================================
    # 6. TIME SERIES
    # =========================================================================
    elif cat_id == "time_series":
        dcol = cfg["date_col"]
        tcol = cfg["target_col"]
        ts_df = df[[dcol, tcol]].copy()
        ts_df[dcol] = pd.to_datetime(ts_df[dcol], errors="coerce")
        ts_df[tcol] = pd.to_numeric(ts_df[tcol], errors="coerce")
        ts_df = ts_df.dropna().sort_values(dcol).reset_index(drop=True)
        # Aggregate duplicate timestamps by mean
        ts_df = ts_df.groupby(dcol, as_index=False)[tcol].mean().sort_values(dcol).reset_index(drop=True)

        dates_str = ts_df[dcol].dt.strftime("%Y-%m-%d").tolist()
        y_vals = ts_df[tcol].values.astype(float)

        if model_id == "seasonal_decomposition":
            period = min(resolved_params["period"], max(2, len(y_vals) // 2))
            dec = seasonal_decompose(pd.Series(y_vals), model="additive", period=period, extrapolate_trend=period)
            out_df = pd.DataFrame({
                dcol: dates_str,
                tcol: np.round(y_vals, 4),
                "trend": np.round(dec.trend.values, 4),
                "seasonal": np.round(dec.seasonal.values, 4),
                "residual": np.round(dec.resid.values, 4),
            })
            seasonal_strength = max(0.0, 1.0 - float(np.var(dec.resid.dropna())) / max(float(np.var((dec.seasonal + dec.resid).dropna())), 1e-9))
            trend_strength = max(0.0, 1.0 - float(np.var(dec.resid.dropna())) / max(float(np.var((dec.trend + dec.resid).dropna())), 1e-9))
            metrics = {
                "Observations": len(y_vals),
                "Period Used": period,
                "Trend Strength (0–1)": _clean_num(trend_strength, 3),
                "Seasonal Strength (0–1)": _clean_num(seasonal_strength, 3),
            }
            charts = [
                {
                    "type": "multi_line",
                    "title": f"Observed Series & Extracted Trend ({tcol})",
                    "labels": dates_str,
                    "series": [
                        {"name": "Observed", "values": [_clean_num(v, 3) for v in y_vals]},
                        {"name": "Trend", "values": [_clean_num(v, 3) for v in dec.trend.values]},
                    ],
                },
                {
                    "type": "multi_line",
                    "title": "Seasonal Cycle & Residual Noise",
                    "labels": dates_str,
                    "series": [
                        {"name": "Seasonal", "values": [_clean_num(v, 3) for v in dec.seasonal.values]},
                        {"name": "Residual", "values": [_clean_num(v, 3) for v in dec.resid.values]},
                    ],
                },
            ]
            interpretation = (
                f"Decomposed '{tcol}' into Trend (strength {metrics['Trend Strength (0–1)']}), "
                f"Seasonality (period={period}, strength {metrics['Seasonal Strength (0–1)']}), and Residuals."
            )
            leakage_steps = ["Series sorted chronologically before additive trend-seasonal decomposition."]
        else:
            horizon = min(resolved_params.get("horizon", 6), max(1, len(y_vals) // 3))
            holdout_n = min(horizon, max(2, len(y_vals) // 5))
            train_y = y_vals[:-holdout_n]
            test_y = y_vals[-holdout_n:]

            # Infer frequency step for future date labels
            deltas = ts_df[dcol].diff().dropna()
            step_delta = deltas.median() if len(deltas) > 0 else pd.Timedelta(days=30)
            last_dt = ts_df[dcol].iloc[-1]
            future_dates = [(last_dt + step_delta * (i + 1)).strftime("%Y-%m-%d") for i in range(horizon)]

            ci_low: Optional[List[float]] = None
            ci_high: Optional[List[float]] = None
            interval_method = ""

            if model_id == "holt_winters":
                sp = resolved_params.get("seasonal_periods", 12)
                use_seasonal = "add" if (sp >= 2 and len(train_y) >= 2 * sp) else None
                m_val = ExponentialSmoothing(train_y, trend="add", seasonal=use_seasonal, seasonal_periods=sp if use_seasonal else None).fit(optimized=True)
                val_pred = m_val.forecast(holdout_n)
                m_full = ExponentialSmoothing(y_vals, trend="add", seasonal=use_seasonal, seasonal_periods=sp if use_seasonal else None).fit(optimized=True)
                future_pred = m_full.forecast(horizon)
                # 95% prediction interval from 1,000 simulated future paths of the fitted
                # state-space model (statsmodels), so it widens with the horizon as it should
                sims = np.asarray(m_full.simulate(nsimulations=horizon, repetitions=1000, error="add", anchor="end", **_seed_kwarg(m_full.simulate, 42)))
                sims = sims.reshape(horizon, -1)
                ci_low = np.percentile(sims, 2.5, axis=1).tolist()
                ci_high = np.percentile(sims, 97.5, axis=1).tolist()
                interval_method = "Simulated, 1,000 paths"

            elif model_id == "arima":
                order = (resolved_params["p"], resolved_params["d"], resolved_params["q"])
                m_val = SARIMAX(train_y, order=order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                val_pred = np.asarray(m_val.forecast(holdout_n))
                m_full = SARIMAX(y_vals, order=order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                fc = m_full.get_forecast(steps=horizon)
                future_pred = np.asarray(fc.predicted_mean)
                ci = np.asarray(fc.conf_int(alpha=0.05))
                ci_low = ci[:, 0].tolist()
                ci_high = ci[:, 1].tolist()
                interval_method = "Analytic (statsmodels)"

            elif model_id == "sarima":
                sp = min(resolved_params["seasonal_period"], max(2, len(train_y) // 3))
                m_val = SARIMAX(train_y, order=(1, 1, 1), seasonal_order=(1, 0, 1, sp), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                val_pred = np.asarray(m_val.forecast(holdout_n))
                m_full = SARIMAX(y_vals, order=(1, 1, 1), seasonal_order=(1, 0, 1, sp), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                fc = m_full.get_forecast(steps=horizon)
                future_pred = np.asarray(fc.predicted_mean)
                ci = np.asarray(fc.conf_int(alpha=0.05))
                ci_low = ci[:, 0].tolist()
                ci_high = ci[:, 1].tolist()
                interval_method = "Analytic (statsmodels)"

            elif model_id == "lag_ml_forecaster":
                n_lags = min(resolved_params["n_lags"], max(2, len(train_y) - 4))

                def _make_lags(arr: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
                    Xs, ys = [], []
                    for i in range(k, len(arr)):
                        Xs.append(arr[i - k: i])
                        ys.append(arr[i])
                    return np.asarray(Xs), np.asarray(ys)

                def _recursive_forecast(est_obj: Any, history: np.ndarray, steps: int, k: int) -> np.ndarray:
                    buf = list(history[-k:])
                    preds = []
                    for _ in range(steps):
                        p = float(est_obj.predict(np.asarray(buf[-k:]).reshape(1, -1))[0])
                        preds.append(p)
                        buf.append(p)
                    return np.asarray(preds)

                X_tr, y_tr = _make_lags(train_y, n_lags)
                gbr_val = GradientBoostingRegressor(random_state=42).fit(X_tr, y_tr)
                val_pred = _recursive_forecast(gbr_val, train_y, holdout_n, n_lags)

                X_all, y_all = _make_lags(y_vals, n_lags)
                gbr_full = GradientBoostingRegressor(random_state=42).fit(X_all, y_all)
                future_pred = _recursive_forecast(gbr_full, y_vals, horizon, n_lags)
                # 95% prediction interval from a rolling-origin backtest: refit from several
                # past origins, forecast `horizon` steps recursively, and measure the real
                # h-step errors. Tree models cannot extrapolate trends, so their errors include
                # systematic drift that simulated noise alone would miss.
                n_obs = len(y_vals)
                n_origins = min(8, n_obs - horizon - (n_lags + 5) + 1)
                step_errors: List[List[float]] = [[] for _ in range(horizon)]
                for origin in range(n_obs - horizon - max(n_origins, 0) + 1, n_obs - horizon + 1):
                    hist = y_vals[:origin]
                    if len(hist) < n_lags + 5:
                        continue
                    bt_model = GradientBoostingRegressor(random_state=42).fit(*_make_lags(hist, n_lags))
                    bt_pred = _recursive_forecast(bt_model, hist, horizon, n_lags)
                    for h in range(horizon):
                        step_errors[h].append(float(y_vals[origin + h] - bt_pred[h]))
                n_backtests = len(step_errors[0])
                if n_backtests >= 2:
                    rmse_h = np.array([math.sqrt(np.mean(np.square(e))) for e in step_errors])
                    rmse_h = np.maximum.accumulate(rmse_h)  # uncertainty never shrinks with the horizon
                    # Student-t multiplier: the error size is estimated from only a few backtests
                    mult = float(scipy_stats.t.ppf(0.975, df=n_backtests - 1))
                    ci_low = (future_pred - mult * rmse_h).tolist()
                    ci_high = (future_pred + mult * rmse_h).tolist()
                    interval_method = f"Backtest, {n_backtests} forecasts"
                else:
                    ci_low = ci_high = None
                    interval_method = "None (series too short)"
            else:
                raise ValueError(f"Unsupported time series model {model_id}")

            rmse = float(np.sqrt(mean_squared_error(test_y, val_pred)))
            mae = float(mean_absolute_error(test_y, val_pred))
            mape = float(np.mean(np.abs((test_y - val_pred) / np.where(np.abs(test_y) < 1e-9, 1.0, np.abs(test_y)))) * 100.0)

            metrics = {
                "Holdout RMSE": _clean_num(rmse, 3),
                "Holdout MAE": _clean_num(mae, 3),
                "Holdout MAPE (%)": _clean_num(mape, 2),
                "Forecast Horizon": horizon,
                "Chronological Holdout Steps": holdout_n,
                "95% Interval Method": interval_method,
            }

            hist_rows = [{dcol: dates_str[i], "type": "Historical", tcol: _clean_num(y_vals[i], 4), "forecast": None, "ci_lower_95": None, "ci_upper_95": None} for i in range(len(y_vals))]
            fc_rows = [
                {
                    dcol: future_dates[i],
                    "type": "Forecast",
                    tcol: None,
                    "forecast": _clean_num(future_pred[i], 4),
                    "ci_lower_95": _clean_num(ci_low[i], 4) if ci_low else None,
                    "ci_upper_95": _clean_num(ci_high[i], 4) if ci_high else None,
                }
                for i in range(horizon)
            ]
            out_df = pd.DataFrame(hist_rows + fc_rows)
            tables.append({"title": f"Future Forecast Table ({horizon} Steps Ahead)", "columns": [dcol, "forecast", "ci_lower_95", "ci_upper_95"], "rows": fc_rows})

            charts = [
                {
                    "type": "forecast",
                    "title": f"{model_meta['name']} — Historical & {horizon}-Step Forecast ({tcol})",
                    "labels": dates_str + future_dates,
                    "historical": [_clean_num(v, 3) for v in y_vals] + [None] * horizon,
                    "forecast": [None] * (len(y_vals) - 1) + [_clean_num(y_vals[-1], 3)] + [_clean_num(v, 3) for v in future_pred],
                    "ci_low": [None] * len(y_vals) + ([_clean_num(v, 3) for v in ci_low] if ci_low else [None] * horizon),
                    "ci_high": [None] * len(y_vals) + ([_clean_num(v, 3) for v in ci_high] if ci_high else [None] * horizon),
                }
            ]
            interpretation = (
                f"{model_meta['name']} achieved chronological holdout MAPE of {_clean_num(mape, 2)}% (RMSE = {_clean_num(rmse, 2)}) "
                f"and generated {horizon} future forecast steps"
                + (f" with 95% prediction intervals ({interval_method.lower()})." if ci_low else " (the series is too short to estimate a prediction interval).")
                + (
                    f" The interval rests on only {n_backtests} backtest forecasts, so treat it as rough."
                    if model_id == "lag_ml_forecaster" and 2 <= n_backtests < 6
                    else ""
                )
            )
            leakage_steps = [
                f"Strict chronological holdout validation (final {holdout_n} timestamps reserved for testing; zero random shuffling).",
                "Forecast refit on full ordered series only after holdout error estimation.",
            ]

    # =========================================================================
    # 7. STATISTICAL MODELING & ECONOMETRICS
    # =========================================================================
    elif cat_id == "statistical_econometrics":
        if model_id == "descriptive_normality":
            num_cols = [c for c in profile["numeric_cols"] if c not in profile["id_like_cols"]][:15]
            rows = []
            normal_count = 0
            for c in num_cols:
                s = df[c].dropna().astype(float)
                if len(s) < 3:
                    continue
                q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
                iqr = q3 - q1
                outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
                sh_stat, sh_p = scipy_stats.shapiro(s.sample(min(len(s), 500), random_state=42)) if len(s) >= 3 and s.std() > 0 else (1.0, 1.0)
                is_norm = sh_p >= 0.05
                if is_norm:
                    normal_count += 1
                rows.append({
                    "column": c,
                    "mean": _clean_num(s.mean(), 3),
                    "median": _clean_num(s.median(), 3),
                    "std": _clean_num(s.std(), 3),
                    "skewness": _clean_num(s.skew(), 3),
                    "kurtosis": _clean_num(s.kurtosis(), 3),
                    "iqr_outliers": outliers,
                    "shapiro_p": _clean_num(sh_p, 4),
                    "normal_at_5pct": "Yes" if is_norm else "No",
                })
            out_df = pd.DataFrame(rows)
            metrics = {
                "Numeric Columns Analyzed": len(rows),
                "Normally Distributed (p >= 0.05)": normal_count,
                "Non-Normal Columns": len(rows) - normal_count,
                "Total Rows": len(df),
            }
            tables.append({"title": "Distributional & Shapiro-Wilk Normality Diagnostics", "columns": list(out_df.columns), "rows": rows})
            charts.append({
                "type": "barh",
                "title": "Absolute Skewness by Numeric Feature",
                "labels": [r["column"] for r in rows[:12]],
                "values": [abs(r["skewness"] or 0.0) for r in rows[:12]],
                "unit": "",
            })
            interpretation = f"Evaluated {len(rows)} numeric columns: {normal_count} pass Shapiro-Wilk normality (p >= 0.05), while {len(rows) - normal_count} exhibit skewed or heavy-tailed distributions."

        elif model_id == "correlation_analysis":
            method = resolved_params.get("method", "pearson")
            num_cols = [c for c in profile["numeric_cols"] if c not in profile["id_like_cols"] and c not in profile["constant_cols"]][:12]
            corr_df = df[num_cols].corr(method=method).round(4)
            out_df = corr_df.reset_index().rename(columns={"index": "feature"})

            pairs = []
            for i in range(len(num_cols)):
                for j in range(i + 1, len(num_cols)):
                    c1, c2 = num_cols[i], num_cols[j]
                    sub = df[[c1, c2]].dropna()
                    if len(sub) >= 3:
                        r, p = scipy_stats.pearsonr(sub[c1], sub[c2]) if method == "pearson" else scipy_stats.spearmanr(sub[c1], sub[c2])
                        pairs.append({"feature_1": c1, "feature_2": c2, "correlation": _clean_num(r, 4), "p_value": _clean_num(p, 5), "significant_5pct": "Yes" if p < 0.05 else "No"})
            pairs.sort(key=lambda x: abs(x["correlation"] or 0.0), reverse=True)
            top = pairs[0] if pairs else None
            metrics = {
                "Method": method.title(),
                "Variables Compared": len(num_cols),
                "Significant Pairs (p < 0.05)": sum(1 for p in pairs if p["significant_5pct"] == "Yes"),
                "Strongest Pair |r|": abs(top["correlation"]) if top else 0.0,
            }
            charts = [{
                "type": "heatmap",
                "title": f"{method.title()} Correlation Matrix",
                "labels": num_cols,
                "matrix": corr_df.fillna(0).values.tolist(),
            }]
            tables.append({"title": "Top Correlated Variable Pairs", "columns": ["feature_1", "feature_2", "correlation", "p_value", "significant_5pct"], "rows": pairs[:15]})
            interpretation = (
                f"Strongest {method} correlation observed between '{top['feature_1']}' and '{top['feature_2']}' (r = {top['correlation']}, p = {top['p_value']})."
                if top else "Computed correlation matrix across numeric columns."
            )

        elif model_id == "ttest_mannwhitney":
            tcol = cfg["target_col"]
            gcol = cfg["group_col"]
            alpha = float(resolved_params["alpha"])
            sub = df[[gcol, tcol]].dropna()
            groups = sub[gcol].astype(str).unique().tolist()
            if len(groups) != 2:
                raise ValueError(f"Grouping column '{gcol}' has {len(groups)} groups; Welch T-Test requires exactly 2.")
            g1 = sub[sub[gcol].astype(str) == groups[0]][tcol].astype(float).values
            g2 = sub[sub[gcol].astype(str) == groups[1]][tcol].astype(float).values
            t_stat, t_p = scipy_stats.ttest_ind(g1, g2, equal_var=False)
            u_stat, u_p = scipy_stats.mannwhitneyu(g1, g2, alternative="two-sided")
            pooled = math.sqrt(((len(g1) - 1) * np.var(g1, ddof=1) + (len(g2) - 1) * np.var(g2, ddof=1)) / max(len(g1) + len(g2) - 2, 1))
            cohens_d = (float(np.mean(g1)) - float(np.mean(g2))) / pooled if pooled > 0 else 0.0

            sig = t_p < alpha
            metrics = {
                "Welch t-statistic": _clean_num(t_stat, 4),
                "Welch p-value": _clean_num(t_p, 5),
                "Mann-Whitney U p-value": _clean_num(u_p, 5),
                "Cohen's d Effect Size": _clean_num(cohens_d, 3),
                f"Significant (p < {alpha})": "Yes" if sig else "No",
            }
            g_rows = [
                {"group": groups[0], "n": len(g1), "mean": _clean_num(np.mean(g1), 3), "median": _clean_num(np.median(g1), 3), "std": _clean_num(np.std(g1, ddof=1), 3)},
                {"group": groups[1], "n": len(g2), "mean": _clean_num(np.mean(g2), 3), "median": _clean_num(np.median(g2), 3), "std": _clean_num(np.std(g2, ddof=1), 3)},
            ]
            out_df = pd.DataFrame(g_rows)
            tables.append({"title": "Group Summary Statistics", "columns": ["group", "n", "mean", "median", "std"], "rows": g_rows})
            charts = [{"type": "bar", "title": f"Mean '{tcol}' by '{gcol}'", "labels": [groups[0], groups[1]], "values": [g_rows[0]["mean"], g_rows[1]["mean"]]}]
            cohens_d_clean = metrics["Cohen's d Effect Size"]
            interpretation = (
                f"Comparing '{tcol}' between '{groups[0]}' (mean={g_rows[0]['mean']}) and '{groups[1]}' (mean={g_rows[1]['mean']}): "
                f"{'Statistically significant difference detected' if sig else 'No statistically significant difference'} (Welch p={metrics['Welch p-value']}, Cohen's d={cohens_d_clean})."
            )

        elif model_id == "anova_kruskal":
            tcol = cfg["target_col"]
            gcol = cfg["group_col"]
            alpha = float(resolved_params["alpha"])
            sub = df[[gcol, tcol]].dropna()
            grouped = [(str(k), grp[tcol].astype(float).values) for k, grp in sub.groupby(gcol) if len(grp) >= 2]
            if len(grouped) < 2:
                raise ValueError("Need at least 2 groups with >= 2 samples each for ANOVA.")
            arrays = [arr for _, arr in grouped]
            f_stat, f_p = scipy_stats.f_oneway(*arrays)
            h_stat, h_p = scipy_stats.kruskal(*arrays)
            grand_mean = float(sub[tcol].mean())
            ss_between = sum(len(a) * (float(np.mean(a)) - grand_mean) ** 2 for a in arrays)
            ss_total = float(np.sum((sub[tcol].values - grand_mean) ** 2))
            eta_sq = ss_between / ss_total if ss_total > 0 else 0.0

            sig = f_p < alpha
            metrics = {
                "ANOVA F-statistic": _clean_num(f_stat, 4),
                "ANOVA p-value": _clean_num(f_p, 5),
                "Kruskal-Wallis p-value": _clean_num(h_p, 5),
                "Eta-Squared (Effect Size)": _clean_num(eta_sq, 4),
                f"Significant (p < {alpha})": "Yes" if sig else "No",
            }
            g_rows = [
                {"group": name, "n": len(arr), "mean": _clean_num(np.mean(arr), 3), "median": _clean_num(np.median(arr), 3), "std": _clean_num(np.std(arr, ddof=1), 3)}
                for name, arr in grouped
            ]
            out_df = pd.DataFrame(g_rows)
            tables.append({"title": f"Group Breakdown ({gcol})", "columns": ["group", "n", "mean", "median", "std"], "rows": g_rows})
            charts = [{"type": "bar", "title": f"Group Means of '{tcol}' across '{gcol}'", "labels": [r["group"] for r in g_rows], "values": [r["mean"] for r in g_rows]}]
            interpretation = (
                f"One-Way ANOVA across {len(grouped)} groups of '{gcol}' on '{tcol}': "
                f"{'Significant difference across groups' if sig else 'No significant difference across groups'} (F={metrics['ANOVA F-statistic']}, p={metrics['ANOVA p-value']}, eta²={metrics['Eta-Squared (Effect Size)']})."
            )

        elif model_id == "chi_square_test":
            c1 = cfg["cat_col_1"]
            c2 = cfg["cat_col_2"]
            alpha = float(resolved_params["alpha"])
            ct = pd.crosstab(df[c1].astype(str), df[c2].astype(str))
            chi2, p_val, dof, _ = scipy_stats.chi2_contingency(ct)
            n_tot = int(ct.values.sum())
            min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
            cramers_v = math.sqrt(chi2 / (n_tot * max(min_dim, 1))) if n_tot > 0 else 0.0
            sig = p_val < alpha
            metrics = {
                "Chi-Square Statistic": _clean_num(chi2, 4),
                "p-value": _clean_num(p_val, 5),
                "Degrees of Freedom": int(dof),
                "Cramér's V Association": _clean_num(cramers_v, 4),
                f"Associated (p < {alpha})": "Yes" if sig else "No",
            }
            out_df = ct.reset_index()
            tables.append({"title": f"Contingency Table ({c1} vs {c2})", "columns": [str(c) for c in out_df.columns], "rows": out_df.to_dict(orient="records")})
            charts = [{
                "type": "confusion_matrix",
                "title": f"Contingency Heatmap: {c1} vs {c2}",
                "labels": [str(c) for c in ct.columns],
                "row_labels": [str(r) for r in ct.index],
                "matrix": ct.values.tolist(),
            }]
            cramers_v_clean = metrics["Cramér's V Association"]
            interpretation = (
                f"Chi-Square test between '{c1}' and '{c2}': "
                f"{'Statistically significant association found' if sig else 'Variables appear statistically independent'} (chi²={metrics['Chi-Square Statistic']}, p={metrics['p-value']}, Cramér's V={cramers_v_clean})."
            )

        elif model_id == "ols_econometrics":
            tcol = cfg["target_col"]
            fcols = cfg.get("feature_cols") or _auto_select_features(df, profile, [tcol], numeric_only=True)
            fcols = [c for c in fcols if c in profile["numeric_cols"] and c != tcol]
            cfg["feature_cols"] = fcols
            sub = df[fcols + [tcol]].dropna()
            X_mat = sm.add_constant(sub[fcols].astype(float))
            y_vec = sub[tcol].astype(float)
            ols = sm.OLS(y_vec, X_mat).fit()

            # Compute VIF for predictors
            vifs = {}
            if len(fcols) >= 2:
                vals = X_mat.values
                for idx, col_name in enumerate(X_mat.columns):
                    if col_name != "const":
                        try:
                            vifs[col_name] = _clean_num(variance_inflation_factor(vals, idx), 2)
                        except Exception:
                            vifs[col_name] = None

            dw = float(sm.stats.stattools.durbin_watson(ols.resid))
            metrics = {
                "R²": _clean_num(ols.rsquared, 4),
                "Adjusted R²": _clean_num(ols.rsquared_adj, 4),
                "F-statistic": _clean_num(ols.fvalue, 3),
                "Prob (F-stat)": _clean_num(ols.f_pvalue, 5),
                "AIC": _clean_num(ols.aic, 2),
                "BIC": _clean_num(ols.bic, 2),
                "Durbin-Watson": _clean_num(dw, 3),
            }
            ci_df = ols.conf_int()
            coef_rows = []
            for cname in X_mat.columns:
                coef_rows.append({
                    "term": str(cname),
                    "coef": _clean_num(ols.params[cname], 4),
                    "std_err": _clean_num(ols.bse[cname], 4),
                    "t_stat": _clean_num(ols.tvalues[cname], 3),
                    "p_value": _clean_num(ols.pvalues[cname], 5),
                    "ci_low_95": _clean_num(ci_df.loc[cname, 0], 4),
                    "ci_high_95": _clean_num(ci_df.loc[cname, 1], 4),
                    "vif": vifs.get(cname),
                })
            out_df = sub.copy()
            out_df["ols_fitted"] = np.round(ols.fittedvalues.values, 4)
            out_df["ols_residual"] = np.round(ols.resid.values, 4)
            tables.append({"title": "Econometric OLS Coefficient Table", "columns": ["term", "coef", "std_err", "t_stat", "p_value", "ci_low_95", "ci_high_95", "vif"], "rows": coef_rows})
            non_const = [r for r in coef_rows if r["term"] != "const"]
            charts = [
                {
                    "type": "barh",
                    "title": "Coefficient |t-statistics| (Statistical Significance)",
                    "labels": [r["term"] for r in non_const],
                    "values": [abs(r["t_stat"] or 0.0) for r in non_const],
                    "unit": "|t|",
                },
                {
                    "type": "scatter_diagonal",
                    "title": f"OLS Actual vs. Fitted ({tcol})",
                    "x_label": "Actual",
                    "y_label": "Fitted",
                    "points": [{"x": _clean_num(y_vec.values[i], 3), "y": _clean_num(ols.fittedvalues.values[i], 3)} for i in range(min(len(y_vec), 250))],
                },
            ]
            sig_terms = [r["term"] for r in non_const if (r["p_value"] or 1.0) < 0.05]
            interpretation = (
                f"Econometric OLS model explains {round(ols.rsquared_adj * 100, 1)}% (Adjusted R²) of '{tcol}' "
                f"(F={metrics['F-statistic']}, p={metrics['Prob (F-stat)']}). Statistically significant predictors (p<0.05): {', '.join(sig_terms) or 'None'}."
            )
        leakage_steps = ["Classical statistical inference computed directly on clean non-missing observations with exact hypothesis tests."]

    # =========================================================================
    # 8. NLP & TEXT ANALYTICS
    # =========================================================================
    elif cat_id == "nlp":
        text_col = cfg["text_col"]
        docs = df[text_col].fillna("").astype(str).tolist()

        if model_id == "tfidf_analysis":
            top_n = resolved_params["top_n"]
            vec = TfidfVectorizer(stop_words="english", max_features=500, ngram_range=(1, 2))
            mat = vec.fit_transform(docs)
            vocab = vec.get_feature_names_out()
            mean_scores = np.asarray(mat.mean(axis=0)).ravel()
            doc_freq = np.asarray((mat > 0).sum(axis=0)).ravel()
            order = np.argsort(mean_scores)[::-1][:top_n]
            rows = [
                {"term": str(vocab[i]), "mean_tfidf": _clean_num(mean_scores[i], 5), "doc_frequency": int(doc_freq[i])}
                for i in order
            ]
            word_counts = [len(d.split()) for d in docs]
            out_df = pd.DataFrame(rows)
            metrics = {
                "Documents": len(docs),
                "Unique Vocabulary Terms": len(vocab),
                "Avg Words / Document": _clean_num(np.mean(word_counts), 1),
                "Top Defining Term": rows[0]["term"] if rows else "N/A",
            }
            tables.append({"title": f"Top {len(rows)} Weighted TF-IDF Terms", "columns": ["term", "mean_tfidf", "doc_frequency"], "rows": rows})
            charts = [{
                "type": "barh",
                "title": "Top Corpus Terms by Mean TF-IDF Weight",
                "labels": [r["term"] for r in rows[:15]],
                "values": [r["mean_tfidf"] for r in rows[:15]],
                "unit": "",
            }]
            interpretation = f"Analyzed {len(docs)} text documents ({len(vocab)} unique terms). Most distinctive terms include: {', '.join(r['term'] for r in rows[:5])}."

        elif model_id in ("lda_topic_modeling", "nmf_topic_modeling"):
            n_topics = min(resolved_params["n_topics"], max(2, len(docs) - 1))
            if model_id == "lda_topic_modeling":
                vec = CountVectorizer(stop_words="english", max_features=400, min_df=1)
                dtm = vec.fit_transform(docs)
                topic_model = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=20)
                doc_topics = topic_model.fit_transform(dtm)
            else:
                vec = TfidfVectorizer(stop_words="english", max_features=400, min_df=1)
                dtm = vec.fit_transform(docs)
                topic_model = NMF(n_components=n_topics, random_state=42, max_iter=400)
                doc_topics = topic_model.fit_transform(dtm)

            vocab = vec.get_feature_names_out()
            dom_topic = np.argmax(doc_topics, axis=1)
            topic_rows = []
            for t_idx, comp in enumerate(topic_model.components_):
                top_words = [str(vocab[i]) for i in np.argsort(comp)[::-1][:8]]
                count = int(np.sum(dom_topic == t_idx))
                topic_rows.append({
                    "topic": f"Topic {t_idx + 1}",
                    "document_count": count,
                    "top_keywords": ", ".join(top_words),
                })

            out_df = df.copy()
            out_df["dominant_topic"] = [f"Topic {int(t) + 1}" for t in dom_topic]
            out_df["topic_confidence"] = np.round(np.max(doc_topics, axis=1) / np.maximum(np.sum(doc_topics, axis=1), 1e-9), 4)

            metrics = {
                "Documents Modeled": len(docs),
                "Topics Discovered": n_topics,
                "Vocabulary Size": len(vocab),
            }
            tables.append({"title": "Discovered Latent Topics & Keywords", "columns": ["topic", "document_count", "top_keywords"], "rows": topic_rows})
            charts = [{
                "type": "bar",
                "title": "Document Distribution Across Discovered Topics",
                "labels": [r["topic"] for r in topic_rows],
                "values": [r["document_count"] for r in topic_rows],
            }]
            interpretation = f"Extracted {n_topics} coherent themes across {len(docs)} documents using {model_meta['name']}."

        elif model_id == "text_clustering":
            k = min(resolved_params["n_clusters"], max(2, len(docs) - 1))
            vec = TfidfVectorizer(stop_words="english", max_features=500)
            X_tf = vec.fit_transform(docs)
            km = KMeans(n_clusters=k, random_state=42, n_init="auto")
            labels = km.fit_predict(X_tf)
            vocab = vec.get_feature_names_out()

            cluster_rows = []
            for c_idx in range(k):
                center = km.cluster_centers_[c_idx]
                top_terms = [str(vocab[i]) for i in np.argsort(center)[::-1][:7]]
                cluster_rows.append({"cluster": f"Cluster {c_idx}", "documents": int(np.sum(labels == c_idx)), "defining_terms": ", ".join(top_terms)})

            out_df = df.copy()
            out_df["text_cluster"] = [f"Cluster {int(l)}" for l in labels]
            sil = silhouette_score(X_tf, labels) if len(set(labels)) >= 2 and len(set(labels)) < len(docs) else None
            metrics = {"Documents": len(docs), "Clusters": k, "Silhouette Score": _clean_num(sil, 4) if sil is not None else "N/A"}
            tables.append({"title": "Text Cluster Keyword Profiles", "columns": ["cluster", "documents", "defining_terms"], "rows": cluster_rows})
            charts = [{"type": "bar", "title": "Documents per Text Cluster", "labels": [r["cluster"] for r in cluster_rows], "values": [r["documents"] for r in cluster_rows]}]
            interpretation = f"Grouped {len(docs)} documents into {k} semantic clusters via TF-IDF + K-Means."

        elif model_id == "text_classification":
            tcol = cfg["target_col"]
            work = df[[text_col, tcol]].dropna().copy()
            X_txt = work[text_col].astype(str)
            le = LabelEncoder()
            y = le.fit_transform(work[tcol].astype(str))
            class_names = [str(c) for c in le.classes_]
            test_size = float(resolved_params["test_size"])
            strat = y if pd.Series(y).value_counts().min() >= 2 else None
            X_tr, X_te, y_tr, y_te = train_test_split(X_txt, y, test_size=test_size, random_state=42, stratify=strat)

            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=1000, ngram_range=(1, 2))),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ])
            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_te)
            acc = float(accuracy_score(y_te, y_pred))
            f1 = float(f1_score(y_te, y_pred, average="weighted", zero_division=0))

            out_df = work.copy()
            out_df["predicted_" + tcol] = le.inverse_transform(pipe.predict(X_txt))
            cm = confusion_matrix(y_te, y_pred, labels=list(range(len(class_names))))
            metrics = {"Test Accuracy": _clean_num(acc), "Weighted F1": _clean_num(f1), "Classes": len(class_names), "Test Docs": len(X_te)}
            charts = [{"type": "confusion_matrix", "title": "Text Classifier Confusion Matrix", "labels": class_names, "matrix": cm.tolist()}]
            interpretation = f"TF-IDF + Logistic Regression achieved {round(acc * 100, 1)}% test accuracy classifying '{text_col}' into {len(class_names)} categories."
            leakage_steps = ["TF-IDF vocabulary and IDF weights fitted strictly inside training split (zero test-corpus leakage)."]

        if not leakage_steps:
            leakage_steps = ["Unsupervised corpus text normalization and English stop-word filtering applied cleanly."]

    # =========================================================================
    # 9. ASSOCIATION RULES (MARKET BASKET)
    # =========================================================================
    elif cat_id == "association_rules":
        min_sup = float(resolved_params["min_support"])
        min_conf = float(resolved_params["min_confidence"])

        if len(profile["binary_cols"]) >= 3:
            bcols = [c for c in profile["binary_cols"] if c not in profile["constant_cols"]]
            basket = df[bcols].fillna(0).astype(float).gt(0)
        else:
            tlist_col = profile["transaction_list_cols"][0]
            items_lists = df[tlist_col].dropna().astype(str).apply(lambda s: [x.strip() for x in s.replace(";", ",").split(",") if x.strip()])
            all_items = sorted({item for row in items_lists for item in row})
            basket = pd.DataFrame([{it: (it in row) for it in all_items} for row in items_lists], dtype=bool)

        freq = apriori(basket, min_support=min_sup, use_colnames=True) if model_id == "apriori_rules" else fpgrowth(basket, min_support=min_sup, use_colnames=True)
        if len(freq) == 0:
            raise ValueError(f"No frequent itemsets found at min_support={min_sup}. Try lowering Min Support.")

        rules = association_rules(freq, metric="confidence", min_threshold=min_conf)
        if len(rules) == 0:
            raise ValueError(f"Found {len(freq)} frequent itemsets, but 0 rules met min_confidence={min_conf}. Try lowering Min Confidence.")

        rules = rules.sort_values(["lift", "confidence"], ascending=False).head(50).copy()
        rule_rows = []
        for _, r in rules.iterrows():
            ant = ", ".join(sorted(list(r["antecedents"])))
            con = ", ".join(sorted(list(r["consequents"])))
            rule_rows.append({
                "rule": f"{ant} => {con}",
                "antecedents": ant,
                "consequents": con,
                "support": _clean_num(r["support"], 4),
                "confidence": _clean_num(r["confidence"], 4),
                "lift": _clean_num(r["lift"], 3),
            })
        out_df = pd.DataFrame(rule_rows)
        top_r = rule_rows[0]
        metrics = {
            "Transactions": len(basket),
            "Frequent Itemsets": len(freq),
            "Rules Discovered": len(rule_rows),
            "Max Lift": top_r["lift"],
            "Top Rule": top_r["rule"],
        }
        tables.append({"title": "Top Ranked Association Rules", "columns": ["rule", "support", "confidence", "lift"], "rows": rule_rows[:20]})
        charts = [{
            "type": "scatter_zero",
            "title": "Association Rules: Support vs. Confidence",
            "x_label": "Support",
            "y_label": "Confidence",
            "points": [{"x": r["support"], "y": r["confidence"]} for r in rule_rows[:40]],
        }]
        interpretation = (
            f"Discovered {len(rule_rows)} association rules across {len(basket)} transactions. "
            f"Strongest rule: '{top_r['rule']}' (Support={top_r['support']}, Confidence={top_r['confidence']}, Lift={top_r['lift']})."
        )
        leakage_steps = ["Transactional basket matrix converted to strict boolean indicators prior to pattern mining."]

    # =========================================================================
    # 10. SURVIVAL ANALYSIS
    # =========================================================================
    elif cat_id == "survival_analysis":
        dur_col = cfg["duration_col"]
        evt_col = cfg["event_col"]
        sub = df.dropna(subset=[dur_col, evt_col]).copy()
        durations = sub[dur_col].astype(float)
        events = sub[evt_col].astype(int)

        if model_id == "kaplan_meier":
            kmf = KaplanMeierFitter()
            kmf.fit(durations, event_observed=events, label="Overall Survival")
            med_surv = kmf.median_survival_time_
            sf = kmf.survival_function_.reset_index()
            sf.columns = ["timeline", "survival_probability"]
            ci = kmf.confidence_interval_
            sf["ci_lower_95"] = ci.iloc[:, 0].values
            sf["ci_upper_95"] = ci.iloc[:, 1].values
            out_df = sf.round(4)

            metrics = {
                "Subjects": len(sub),
                "Observed Events": int(events.sum()),
                "Censored Observations": int((events == 0).sum()),
                "Median Survival Time": _clean_num(med_surv, 2) if np.isfinite(med_surv) else "Not Reached",
                "Final Survival Prob": _clean_num(float(sf["survival_probability"].iloc[-1]), 4),
            }
            charts = [{
                "type": "multi_line",
                "title": f"Kaplan-Meier Survival Curve ({dur_col})",
                "labels": [str(_clean_num(t, 1)) for t in sf["timeline"].values],
                "series": [
                    {"name": "Survival Probability", "values": [_clean_num(v, 4) for v in sf["survival_probability"].values]},
                    {"name": "95% Lower CI", "values": [_clean_num(v, 4) for v in sf["ci_lower_95"].values]},
                    {"name": "95% Upper CI", "values": [_clean_num(v, 4) for v in sf["ci_upper_95"].values]},
                ],
            }]
            interpretation = (
                f"Kaplan-Meier estimator analyzed {len(sub)} subjects ({int(events.sum())} events, {int((events == 0).sum())} right-censored). "
                f"Median survival time = {metrics['Median Survival Time']}."
            )

        elif model_id == "cox_ph":
            covs = [c for c in profile["numeric_cols"] if c not in (dur_col, evt_col) and c not in profile["constant_cols"] and c not in profile["id_like_cols"]]
            if not covs:
                raise ValueError("Cox Proportional Hazards requires at least 1 additional numeric covariate beyond duration and event.")
            cox_df = sub[covs + [dur_col, evt_col]].dropna().copy()
            cph = CoxPHFitter(penalizer=float(resolved_params["penalizer"]))
            cph.fit(cox_df, duration_col=dur_col, event_col=evt_col)
            summ = cph.summary.reset_index().rename(columns={"covariate": "feature"})
            rows = [
                {
                    "feature": str(r["feature"]),
                    "coef": _clean_num(r["coef"], 4),
                    "hazard_ratio": _clean_num(r["exp(coef)"], 4),
                    "p_value": _clean_num(r["p"], 5),
                }
                for _, r in summ.iterrows()
            ]
            out_df = pd.DataFrame(rows)
            metrics = {
                "Concordance Index (C-index)": _clean_num(cph.concordance_index_, 4),
                "Log-Likelihood Ratio p": _clean_num(cph.log_likelihood_ratio_test().p_value, 5),
                "AIC (partial)": _clean_num(cph.AIC_partial_, 2),
                "Subjects": len(cox_df),
            }
            tables.append({"title": "Cox Proportional Hazards Ratios", "columns": ["feature", "coef", "hazard_ratio", "p_value"], "rows": rows})
            charts = [{
                "type": "barh",
                "title": "Hazard Ratios by Covariate (>1 increases hazard)",
                "labels": [r["feature"] for r in rows],
                "values": [r["hazard_ratio"] for r in rows],
                "unit": "HR",
            }]
            interpretation = f"Cox PH achieved Concordance Index = {metrics['Concordance Index (C-index)']} across {len(cox_df)} subjects."
        leakage_steps = ["Right-censored observations preserved explicitly without dropping censored subjects."]

    # =========================================================================
    # 11. AUTOML BENCHMARK ARENAS
    # =========================================================================
    elif cat_id == "automl":
        tcol = cfg["target_col"]
        fcols = _resolve_supervised_features(df, profile, tcol, cfg.get("feature_cols"))
        cfg["feature_cols"] = fcols
        work = df[fcols + [tcol]].dropna(subset=[tcol]).copy()
        test_size = float(resolved_params["test_size"])
        cv_folds = min(int(resolved_params["cv_folds"]), max(2, len(work) // 6))

        if model_id == "automl_regression":
            X, y = work[fcols], work[tcol].astype(float)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
            candidates = [
                ("Linear Regression", LinearRegression()),
                ("Ridge Regression", Ridge(alpha=1.0)),
                ("Lasso Regression", Lasso(alpha=0.1, max_iter=3000)),
                ("Decision Tree", DecisionTreeRegressor(max_depth=6, random_state=42)),
                ("Random Forest", RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=-1)),
                ("XGBoost", XGBRegressor(n_estimators=80, max_depth=5, random_state=42, verbosity=0)),
                ("SVR (RBF)", SVR(C=10.0)),
            ]
            leaderboard = []
            best_pipe = None
            best_score = -1e9
            best_name = ""
            kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            for cname, est in candidates:
                pre, _, _ = _build_preprocessor(X_train)
                pipe = Pipeline([("pre", pre), ("model", est)])
                cv_r2 = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=kf, scoring="r2")))
                pipe.fit(X_train, y_train)
                preds = pipe.predict(X_test)
                t_r2 = float(r2_score(y_test, preds))
                t_rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
                leaderboard.append({"model": cname, "cv_r2": _clean_num(cv_r2, 4), "test_r2": _clean_num(t_r2, 4), "test_rmse": _clean_num(t_rmse, 3)})
                if cv_r2 > best_score:
                    best_score = cv_r2
                    best_pipe = pipe
                    best_name = cname

            leaderboard.sort(key=lambda r: r["cv_r2"] if r["cv_r2"] is not None else -999, reverse=True)
            best_preds_test = best_pipe.predict(X_test)
            out_df = work.copy()
            out_df["best_model_prediction"] = np.round(best_pipe.predict(X), 4)
            metrics = {
                "Winning Model": best_name,
                "Winner CV R²": leaderboard[0]["cv_r2"],
                "Winner Test R²": leaderboard[0]["test_r2"],
                "Winner Test RMSE": leaderboard[0]["test_rmse"],
                "Models Benchmarked": len(leaderboard),
            }
            feature_importance = _extract_feature_importance(best_pipe, fcols)
            tables.append({"title": "AutoML Regression Leaderboard (Leakage-Guarded CV)", "columns": ["model", "cv_r2", "test_r2", "test_rmse"], "rows": leaderboard})
            charts = [
                {
                    "type": "barh",
                    "title": f"AutoML Benchmark — {cv_folds}-Fold CV R² Comparison",
                    "labels": [r["model"] for r in leaderboard],
                    "values": [max(0.0, r["cv_r2"] or 0.0) for r in leaderboard],
                    "unit": "R²",
                },
                {
                    "type": "scatter_diagonal",
                    "title": f"Winner ({best_name}): Actual vs. Predicted",
                    "x_label": "Actual",
                    "y_label": "Predicted",
                    "points": [{"x": _clean_num(y_test.values[i], 3), "y": _clean_num(best_preds_test[i], 3)} for i in range(min(len(y_test), 200))],
                },
            ]
            interpretation = f"AutoML Arena benchmarked 7 regressors under {cv_folds}-fold Leakage-Guarded CV. Winner: {best_name} (Test R² = {metrics['Winner Test R²']}, RMSE = {metrics['Winner Test RMSE']})."

        else:
            X = work[fcols]
            le = LabelEncoder()
            y = le.fit_transform(work[tcol].astype(str))
            class_names = [str(c) for c in le.classes_]
            min_cls = int(pd.Series(y).value_counts().min())
            strat = y if min_cls >= 2 else None
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=strat)
            cv_n = min(cv_folds, max(2, int(pd.Series(y_train).value_counts().min())))
            skf = StratifiedKFold(n_splits=cv_n, shuffle=True, random_state=42)
            candidates = [
                ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
                ("Gaussian Naive Bayes", GaussianNB()),
                ("Decision Tree", DecisionTreeClassifier(max_depth=6, random_state=42)),
                ("Random Forest", RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=-1)),
                ("Extra Trees", ExtraTreesClassifier(n_estimators=80, random_state=42, n_jobs=-1)),
                ("XGBoost", XGBClassifier(n_estimators=80, max_depth=5, random_state=42, eval_metric="logloss", verbosity=0)),
                ("SVM (RBF)", SVC(random_state=42)),
            ]
            leaderboard = []
            best_pipe = None
            best_score = -1.0
            best_name = ""
            for cname, est in candidates:
                pre, _, _ = _build_preprocessor(X_train)
                pipe = Pipeline([("pre", pre), ("model", est)])
                cv_f1 = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=skf, scoring="f1_weighted")))
                pipe.fit(X_train, y_train)
                preds = pipe.predict(X_test)
                t_acc = float(accuracy_score(y_test, preds))
                t_f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
                leaderboard.append({"model": cname, "cv_f1": _clean_num(cv_f1, 4), "test_accuracy": _clean_num(t_acc, 4), "test_f1": _clean_num(t_f1, 4)})
                if cv_f1 > best_score:
                    best_score = cv_f1
                    best_pipe = pipe
                    best_name = cname

            leaderboard.sort(key=lambda r: r["cv_f1"] if r["cv_f1"] is not None else -1, reverse=True)
            best_preds_test = best_pipe.predict(X_test)
            out_df = work.copy()
            out_df["best_model_prediction"] = le.inverse_transform(best_pipe.predict(X))
            cm = confusion_matrix(y_test, best_preds_test, labels=list(range(len(class_names))))
            metrics = {
                "Winning Model": best_name,
                "Winner CV F1": leaderboard[0]["cv_f1"],
                "Winner Test Accuracy": leaderboard[0]["test_accuracy"],
                "Winner Test F1": leaderboard[0]["test_f1"],
                "Models Benchmarked": len(leaderboard),
            }
            feature_importance = _extract_feature_importance(best_pipe, fcols)
            tables.append({"title": "AutoML Classification Leaderboard (Stratified CV)", "columns": ["model", "cv_f1", "test_accuracy", "test_f1"], "rows": leaderboard})
            charts = [
                {
                    "type": "barh",
                    "title": f"AutoML Benchmark — {cv_n}-Fold CV Weighted F1",
                    "labels": [r["model"] for r in leaderboard],
                    "values": [r["cv_f1"] or 0.0 for r in leaderboard],
                    "unit": "F1",
                },
                {
                    "type": "confusion_matrix",
                    "title": f"Winner ({best_name}) Confusion Matrix",
                    "labels": class_names,
                    "matrix": cm.tolist(),
                },
            ]
            interpretation = f"AutoML Arena benchmarked 7 classifiers via {cv_n}-fold Stratified CV. Winner: {best_name} (Test Accuracy = {round(metrics['Winner Test Accuracy']*100, 1)}%, F1 = {metrics['Winner Test F1']})."

        if artifacts is not None:
            artifacts.update(
                pipeline=best_pipe,
                features=fcols,
                target=tcol,
                sample=X,
                classes=class_names if model_id != "automl_regression" else None,
            )
        leakage_steps = [
            f"All 7 candidate pipelines fitted preprocessors independently inside each CV fold (zero cross-fold leakage).",
            "Final holdout test partition remained completely untouched during CV model selection.",
        ]

    if tuning:
        before, after = tuning["initial_score"], tuning["best_score"]
        interpretation += f" Tuning tried {tuning['trials']} settings{' before the time limit' if tuning['stopped_early'] else ''}"
        if before is None:
            interpretation += f"; the best reached {tuning['metric']} {after}."
        elif after > before:
            interpretation += f" and raised {tuning['metric']} from {before} to {after}."
        else:
            interpretation += f" and found none better than yours ({tuning['metric']} {before})."
        leakage_steps.append(
            f"Hyperparameters chosen by {tuning['folds']}-fold cross-validation on the training rows only; "
            "the test rows were scored once, afterwards."
        )
        rows = tuning["leaderboard"]
        tables.append({"title": f"Hyperparameter Search ({tuning['folds']}-Fold CV)", "columns": list(rows[0]), "rows": rows})

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    leakage_audit = {
        "framework": "Leakage Guard (Kapoor & Narayanan, Patterns 2023)",
        "status": "attention_recommended" if compat["leakage_alerts"] else "passed",
        "protections_enforced": leakage_steps,
        "alerts": compat["leakage_alerts"],
    }

    model_card = _build_model_card(
        model_meta=model_meta,
        filename=filename,
        profile=profile,
        metrics=metrics,
        params=resolved_params,
        leakage_audit=leakage_audit,
        interpretation=interpretation,
    )

    if tuning:
        model_card["hyperparameter_tuning"] = {k: v for k, v in tuning.items() if k != "leaderboard"}

    python_code = generate_python_code(model_id, filename, cfg, resolved_params, profile, source)

    result_payload = {
        "model_id": model_id,
        "model_name": model_meta["name"],
        "category": cat_id,
        "category_name": CATEGORIES_BY_ID[cat_id]["name"],
        "execution_time_ms": elapsed_ms,
        "config_used": cfg,
        "params_used": resolved_params,
        "tuning": {k: v for k, v in tuning.items() if k != "leaderboard"} if tuning else None,
        "metrics": metrics,
        "interpretation": interpretation,
        "feature_importance": feature_importance,
        "charts": charts,
        "tables": tables,
        "output_preview": _df_preview(out_df, max_rows=100),
        "leakage_audit": leakage_audit,
        "model_card": model_card,
        "python_code": python_code,
    }
    return result_payload, out_df
