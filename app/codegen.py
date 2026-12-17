"""Generate standalone, runnable Python scripts that reproduce a StrataForge model run.

Each script mirrors the corresponding branch of ``app.engine.run_model``: the same
columns, preprocessing, hyperparameters, data-dependent clamps and random seeds, so
running it on the same source file reproduces the run's metrics.

Every value that comes from the user (file name, sheet or table name, column names,
parameters) is written with ``repr()``. Nothing user-supplied is ever pasted into the
script as raw source text or into a comment, so a file or column name cannot inject
code into the downloaded script.
"""

from __future__ import annotations

import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.models_catalog import MODELS_BY_ID

# ---------------------------------------------------------------------------
# Estimator constructors: model_id -> (import line, constructor expression)
# Must stay in step with the estimator choices in app/engine.py.
# ---------------------------------------------------------------------------

Estimator = Callable[[Dict[str, Any]], Tuple[str, str]]


def _md(p: Dict[str, Any]) -> str:
    return repr(p["max_depth"] or None)


REGRESSORS: Dict[str, Estimator] = {
    "linear_regression": lambda p: ("from sklearn.linear_model import LinearRegression", "LinearRegression()"),
    "ridge_regression": lambda p: ("from sklearn.linear_model import Ridge", f"Ridge(alpha={p['alpha']!r})"),
    "lasso_regression": lambda p: ("from sklearn.linear_model import Lasso", f"Lasso(alpha={p['alpha']!r}, max_iter=5000)"),
    "elasticnet_regression": lambda p: (
        "from sklearn.linear_model import ElasticNet",
        f"ElasticNet(alpha={p['alpha']!r}, l1_ratio={p['l1_ratio']!r}, max_iter=5000)",
    ),
    "polynomial_regression": lambda p: (
        "from sklearn.linear_model import Ridge\nfrom sklearn.preprocessing import PolynomialFeatures",
        f'Pipeline([("poly", PolynomialFeatures(degree={p["degree"]!r}, include_bias=False)), ("ridge", Ridge(alpha={p["alpha"]!r}))])',
    ),
    "decision_tree_regressor": lambda p: (
        "from sklearn.tree import DecisionTreeRegressor",
        f"DecisionTreeRegressor(max_depth={p['max_depth']!r}, random_state=42)",
    ),
    "random_forest_regressor": lambda p: (
        "from sklearn.ensemble import RandomForestRegressor",
        f"RandomForestRegressor(n_estimators={p['n_estimators']!r}, max_depth={_md(p)}, random_state=42, n_jobs=-1)",
    ),
    "xgboost_regressor": lambda p: (
        "from xgboost import XGBRegressor",
        f"XGBRegressor(n_estimators={p['n_estimators']!r}, learning_rate={p['learning_rate']!r}, max_depth={p['max_depth']!r}, random_state=42, verbosity=0)",
    ),
    "lightgbm_regressor": lambda p: (
        "from lightgbm import LGBMRegressor",
        f"LGBMRegressor(n_estimators={p['n_estimators']!r}, learning_rate={p['learning_rate']!r}, random_state=42, verbose=-1)",
    ),
    "svr_regressor": lambda p: ("from sklearn.svm import SVR", f"SVR(C={p['C']!r})"),
    "knn_regressor": lambda p: (
        "from sklearn.neighbors import KNeighborsRegressor",
        f"KNeighborsRegressor(n_neighbors=min({p['n_neighbors']!r}, max(1, len(X_train) - 1)))",
    ),
    "mlp_regressor": lambda p: (
        "from sklearn.neural_network import MLPRegressor",
        f"MLPRegressor(hidden_layer_sizes=({p['hidden_units']!r}, {max(8, p['hidden_units'] // 2)!r}), max_iter={p['max_iter']!r}, random_state=42)",
    ),
    "poisson_regressor": lambda p: (
        "from sklearn.linear_model import PoissonRegressor",
        f"PoissonRegressor(alpha={p['alpha']!r}, max_iter=1000)",
    ),
}

CLASSIFIERS: Dict[str, Estimator] = {
    # scikit-learn >= 1.10 takes alpha = 1/C; older versions take C (mirrors engine._logreg_strength)
    "logistic_regression": lambda p: (
        "import inspect\nfrom sklearn.linear_model import LogisticRegression",
        f'LogisticRegression(max_iter=1000, random_state=42, **({{"alpha": 1 / {p["C"]!r}}} '
        f'if "alpha" in inspect.signature(LogisticRegression).parameters else {{"C": {p["C"]!r}}}))',
    ),
    "lda_classifier": lambda p: (
        "from sklearn.discriminant_analysis import LinearDiscriminantAnalysis",
        "LinearDiscriminantAnalysis()",
    ),
    "gaussian_nb": lambda p: ("from sklearn.naive_bayes import GaussianNB", "GaussianNB()"),
    "multinomial_nb": lambda p: ("from sklearn.naive_bayes import MultinomialNB", f"MultinomialNB(alpha={p['alpha']!r})"),
    "decision_tree_classifier": lambda p: (
        "from sklearn.tree import DecisionTreeClassifier",
        f"DecisionTreeClassifier(max_depth={p['max_depth']!r}, random_state=42)",
    ),
    "random_forest_classifier": lambda p: (
        "from sklearn.ensemble import RandomForestClassifier",
        f"RandomForestClassifier(n_estimators={p['n_estimators']!r}, max_depth={_md(p)}, random_state=42, n_jobs=-1)",
    ),
    "extra_trees_classifier": lambda p: (
        "from sklearn.ensemble import ExtraTreesClassifier",
        f"ExtraTreesClassifier(n_estimators={p['n_estimators']!r}, random_state=42, n_jobs=-1)",
    ),
    "xgboost_classifier": lambda p: (
        "from xgboost import XGBClassifier",
        f'XGBClassifier(n_estimators={p["n_estimators"]!r}, learning_rate={p["learning_rate"]!r}, max_depth={p["max_depth"]!r}, random_state=42, eval_metric="logloss", verbosity=0)',
    ),
    "lightgbm_classifier": lambda p: (
        "from lightgbm import LGBMClassifier",
        f"LGBMClassifier(n_estimators={p['n_estimators']!r}, learning_rate={p['learning_rate']!r}, random_state=42, verbose=-1)",
    ),
    # Platt-calibrated SVM; mirrors engine._svm_classifier
    "svm_classifier": lambda p: (
        "from sklearn.calibration import CalibratedClassifierCV\nfrom sklearn.svm import SVC",
        f'(CalibratedClassifierCV(SVC(C={p["C"]!r}, random_state=42), method="sigmoid", cv=min(5, int(pd.Series(y_train).value_counts().min())), ensemble=False) '
        f'if pd.Series(y_train).value_counts().min() >= 2 else SVC(C={p["C"]!r}, random_state=42))',
    ),
    "knn_classifier": lambda p: (
        "from sklearn.neighbors import KNeighborsClassifier",
        f"KNeighborsClassifier(n_neighbors=min({p['n_neighbors']!r}, max(1, len(X_train) - 1)))",
    ),
    "mlp_classifier": lambda p: (
        "from sklearn.neural_network import MLPClassifier",
        f"MLPClassifier(hidden_layer_sizes=({p['hidden_units']!r}, {max(8, p['hidden_units'] // 2)!r}), max_iter={p['max_iter']!r}, random_state=42)",
    ),
}

# Shared preprocessing, identical to engine._build_preprocessor
PREPROCESSOR_FN = '''
def build_preprocessor(X, scaler):
    """Impute + scale numeric columns, impute + one-hot encode the rest (fitted on training rows only)."""
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    transformers = []
    if num_cols:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scaler is not None:
            steps.append(("scaler", scaler))
        transformers.append(("num", Pipeline(steps), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")
'''

PREPROCESSOR_IMPORTS = [
    "from sklearn.compose import ColumnTransformer",
    "from sklearn.impute import SimpleImputer",
    "from sklearn.pipeline import Pipeline",
    "from sklearn.preprocessing import OneHotEncoder",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

EXTRACTED_TABLE_NAME = "extracted_table.csv"
DOCUMENT_EXTENSIONS = (".docx", ".pdf", ".py")


def bundle_data_filename(filename: str) -> str:
    """File name the script reads and the bundle stores the source under.

    Directory parts (either slash style) and control characters are dropped, so the
    name is safe as a single entry in a zip archive.
    """
    name = re.split(r"[\\/]", str(filename or ""))[-1]
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    if name in ("", ".", ".."):
        name = "data" + (os.path.splitext(str(filename or ""))[1] or ".csv")
    return name


def table_schema(df) -> Dict[str, List[str]]:
    """Column types a CSV copy of ``df`` needs to be read back identically."""
    import pandas as pd  # local import: codegen otherwise only builds strings

    text = [str(c) for c in df.columns if df[c].dtype == object or isinstance(df[c].dtype, pd.StringDtype)]
    dates = [str(c) for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    return {"text": text, "dates": dates}


def _loader(filename: str, source: Dict[str, Any]) -> Tuple[List[str], str]:
    """Return (imports, code) that load the source file into ``df`` the way the platform did."""
    ext = (source.get("extension") or os.path.splitext(filename.lower())[1]).lower()
    opts = source.get("read_options") or {}
    enc = opts.get("encoding") or "utf-8"
    sheet = source.get("selected_sheet")
    imports: List[str] = []
    data_path = bundle_data_filename(filename)
    head = f"DATA_PATH = {data_path!r}  # included in the reproducibility bundle; change if your copy lives elsewhere\n"

    if ext in (".csv", ".tsv") or (ext == ".txt" and opts.get("sep")):
        kwargs = [f"sep={opts.get('sep', ',' if ext != '.tsv' else chr(9))!r}", f"encoding={enc!r}"]
        if opts.get("decimal_comma"):
            kwargs += ["decimal=','", "thousands='.'"]
        code = head + f"df = pd.read_csv(DATA_PATH, {', '.join(kwargs)})\n"
    elif ext in (".xlsx", ".xlsm", ".xls"):
        engine = "xlrd" if ext == ".xls" else "openpyxl"
        code = head + f"df = pd.read_excel(DATA_PATH, sheet_name={(sheet if sheet is not None else 0)!r}, engine={engine!r})\n"
    elif ext in (".jsonl", ".ndjson"):
        imports.append("import json")
        code = head + (
            f"with open(DATA_PATH, encoding={enc!r}) as fh:\n"
            "    df = pd.json_normalize([json.loads(line) for line in fh if line.strip()])\n"
        )
    elif ext == ".json":
        imports.append("import json")
        code = head + (
            f"with open(DATA_PATH, encoding={enc!r}) as fh:\n"
            "    raw = json.load(fh)\n"
            "if isinstance(raw, list):\n"
            "    df = pd.json_normalize(raw) if isinstance(raw[0], dict) else pd.DataFrame({\"value\": raw})\n"
            "else:\n"
            "    list_keys = [k for k, v in raw.items() if isinstance(v, list) and v]\n"
            "    if len(list_keys) == 1 and isinstance(raw[list_keys[0]][0], dict):\n"
            "        df = pd.json_normalize(raw[list_keys[0]])\n"
            "    else:\n"
            "        df = pd.DataFrame(raw)\n"
        )
    elif ext == ".parquet":
        code = head + "df = pd.read_parquet(DATA_PATH)\n"
    elif ext == ".feather":
        code = head + "df = pd.read_feather(DATA_PATH)\n"
    elif ext in (".sqlite", ".db"):
        imports.append("import sqlite3")
        table = sheet or ""
        query = 'SELECT * FROM "' + str(table).replace('"', '""') + '"'
        code = head + (
            "conn = sqlite3.connect(DATA_PATH)\n"
            f"df = pd.read_sql_query({query!r}, conn)\n"
            "conn.close()\n"
        )
    elif ext in (".txt", ".md"):
        imports.append("import re")
        code = head + (
            f"with open(DATA_PATH, encoding={enc!r}, errors=\"replace\") as fh:\n"
            "    text = fh.read().strip()\n"
            "lines = [ln.strip() for ln in text.splitlines() if ln.strip()]\n"
            "paras = [p.strip() for p in re.split(r\"\\n\\s*\\n+\", text) if len(p.strip()) >= 10]\n"
            "docs = paras if len(paras) >= 3 else lines\n"
            "df = pd.DataFrame({\"doc_id\": range(1, len(docs) + 1), \"text\": docs})\n"
        )
    else:
        # .docx, .pdf and .py sources: StrataForge extracted a table from the document.
        # Re-implementing that extraction here would not be faithful, so the reproducibility
        # bundle ships the extracted table as CSV, read back with the original column types.
        schema = source.get("table_schema") or {}
        kwargs = []
        if schema.get("text"):
            kwargs.append(f"dtype={ {c: 'str' for c in schema['text']}!r}")
        if schema.get("dates"):
            kwargs.append(f"parse_dates={list(schema['dates'])!r}")
        code = (
            f"# StrataForge extracted a table from the document {os.path.basename(filename)!r}.\n"
            f"# The reproducibility bundle includes it as {EXTRACTED_TABLE_NAME!r} next to this script.\n"
            f"DATA_PATH = {EXTRACTED_TABLE_NAME!r}\n"
            f"df = pd.read_csv({', '.join(['DATA_PATH'] + kwargs)})\n"
        )

    code += (
        "# Same clean-up the platform applies after parsing\n"
        "df = df.dropna(how=\"all\").reset_index(drop=True)\n"
        "df.columns = [str(c).strip() if str(c).strip() else f\"unnamed_{i}\" for i, c in enumerate(df.columns)]\n"
    )
    return imports, code


# ---------------------------------------------------------------------------
# Category bodies
# ---------------------------------------------------------------------------

def _body_regression(model_id: str, cfg: Dict[str, Any], p: Dict[str, Any]) -> Tuple[List[str], str]:
    est_import, est_expr = REGRESSORS[model_id](p)
    imports = PREPROCESSOR_IMPORTS + [
        "import numpy as np",
        "from sklearn.model_selection import train_test_split",
        "from sklearn.preprocessing import StandardScaler",
        "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score",
        est_import,
    ]
    body = PREPROCESSOR_FN + f'''
target = {cfg["target_col"]!r}
features = {cfg["feature_cols"]!r}

work = df[features + [target]].dropna(subset=[target]).copy()
X, y = work[features], work[target].astype(float)

# Split BEFORE fitting any transformer (Leakage Guard)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size={p["test_size"]!r}, random_state=42)

model = {est_expr}
pipe = Pipeline([("pre", build_preprocessor(X_train, StandardScaler())), ("model", model)])
pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)
print(f"Test R²: {{r2_score(y_test, y_pred):.4f}}")
print(f"Train R²: {{r2_score(y_train, pipe.predict(X_train)):.4f}}")
print(f"Test RMSE: {{np.sqrt(mean_squared_error(y_test, y_pred)):.4f}}")
print(f"Test MAE: {{mean_absolute_error(y_test, y_pred):.4f}}")

work["predicted_" + target] = pipe.predict(X)
'''
    return imports, body


def _body_classification(model_id: str, cfg: Dict[str, Any], p: Dict[str, Any]) -> Tuple[List[str], str]:
    est_import, est_expr = CLASSIFIERS[model_id](p)
    scaler = "MinMaxScaler()" if model_id == "multinomial_nb" else "StandardScaler()"
    imports = PREPROCESSOR_IMPORTS + [
        "from sklearn.model_selection import train_test_split",
        f"from sklearn.preprocessing import LabelEncoder, {scaler[:-2]}",
        "from sklearn.metrics import accuracy_score, f1_score",
        est_import,
    ]
    body = PREPROCESSOR_FN + f'''
target = {cfg["target_col"]!r}
features = {cfg["feature_cols"]!r}

work = df[features + [target]].dropna(subset=[target]).copy()
X = work[features]
le = LabelEncoder()
y = le.fit_transform(work[target].astype(str))

# Stratify when every class has at least 2 rows; split BEFORE any preprocessing
stratify = y if pd.Series(y).value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size={p["test_size"]!r}, random_state=42, stratify=stratify)

model = {est_expr}
pipe = Pipeline([("pre", build_preprocessor(X_train, {scaler})), ("model", model)])
pipe.fit(X_train, y_train)

y_pred = pipe.predict(X_test)
print(f"Test Accuracy: {{accuracy_score(y_test, y_pred):.4f}}")
print(f"Weighted F1: {{f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}}")

work["predicted_" + target] = le.inverse_transform(pipe.predict(X))
'''
    return imports, body


def _body_clustering(model_id: str, cfg: Dict[str, Any], p: Dict[str, Any]) -> Tuple[List[str], str]:
    imports = [
        "import numpy as np",
        "from sklearn.impute import SimpleImputer",
        "from sklearn.preprocessing import StandardScaler",
        "from sklearn.metrics import silhouette_score",
    ]
    k_line = f"k = min({p.get('n_clusters', 3)!r}, max(2, len(df) - 1))\n"
    if model_id == "kmeans_clustering":
        imports.append("from sklearn.cluster import KMeans")
        est = 'KMeans(n_clusters=k, random_state=42, n_init="auto")'
    elif model_id == "minibatch_kmeans":
        imports.append("from sklearn.cluster import MiniBatchKMeans")
        est = 'MiniBatchKMeans(n_clusters=k, random_state=42, n_init="auto")'
    elif model_id == "agglomerative_clustering":
        imports.append("from sklearn.cluster import AgglomerativeClustering")
        est = "AgglomerativeClustering(n_clusters=k)"
    elif model_id == "dbscan_clustering":
        imports.append("from sklearn.cluster import DBSCAN")
        k_line = ""
        est = f"DBSCAN(eps={p['eps']!r}, min_samples=min({p['min_samples']!r}, max(2, len(df) // 3)))"
    elif model_id == "gmm_clustering":
        imports.append("from sklearn.mixture import GaussianMixture")
        est = "GaussianMixture(n_components=k, random_state=42)"
    else:  # spectral_clustering
        imports.append("from sklearn.cluster import SpectralClustering")
        est = 'SpectralClustering(n_clusters=k, random_state=42, affinity="nearest_neighbors", n_neighbors=min(10, len(df) - 1))'
    body = f'''
features = {cfg["feature_cols"]!r}
X = SimpleImputer(strategy="median").fit_transform(df[features])
X_scaled = StandardScaler().fit_transform(X)

{k_line}model = {est}
labels = model.fit_predict(X_scaled)

n_found = len(set(labels) - {{-1}})
print(f"Clusters Found: {{n_found}}")
print(f"Noise / Unassigned Points: {{int(np.sum(labels == -1))}}")
if 2 <= len(set(labels)) < len(df):
    print(f"Silhouette Score: {{silhouette_score(X_scaled, labels):.4f}}")

df["cluster_id"] = labels
'''
    return imports, body


def _body_dim_reduction(model_id: str, cfg: Dict[str, Any], p: Dict[str, Any]) -> Tuple[List[str], str]:
    imports = ["import numpy as np", "from sklearn.impute import SimpleImputer", "from sklearn.preprocessing import StandardScaler"]
    n_comp = "2" if model_id == "tsne" else f"min({p.get('n_components', 2)!r}, min(len(features), len(df) - 1))"
    if model_id == "nmf_reduction":
        imports.append("from sklearn.decomposition import NMF")
        fit = (
            "X_in = np.clip(X, 0, None)\n"
            "model = NMF(n_components=n_comp, random_state=42, max_iter=500)\n"
            "embedding = model.fit_transform(X_in)\n"
            'print(f"Reconstruction Error (Frobenius): {model.reconstruction_err_:.4f}")\n'
        )
    else:
        scale = "X_scaled = StandardScaler().fit_transform(X)\n"
        if model_id == "pca":
            imports.append("from sklearn.decomposition import PCA")
            fit = scale + (
                "model = PCA(n_components=n_comp, random_state=42)\n"
                "embedding = model.fit_transform(X_scaled)\n"
                'print(f"Total Variance Explained (%): {model.explained_variance_ratio_.sum() * 100:.2f}")\n'
            )
        elif model_id == "truncated_svd":
            imports.append("from sklearn.decomposition import TruncatedSVD")
            fit = scale + (
                "model = TruncatedSVD(n_components=n_comp, random_state=42)\n"
                "embedding = model.fit_transform(X_scaled)\n"
                'print(f"Total Variance Explained (%): {model.explained_variance_ratio_.sum() * 100:.2f}")\n'
            )
        elif model_id == "tsne":
            imports.append("from sklearn.manifold import TSNE")
            fit = scale + (
                f"perplexity = min({p['perplexity']!r}, max(3.0, (len(df) - 1) / 3.0))\n"
                'model = TSNE(n_components=2, perplexity=perplexity, random_state=42, init="pca", learning_rate="auto")\n'
                "embedding = model.fit_transform(X_scaled)\n"
                'print(f"KL Divergence: {model.kl_divergence_:.4f}")\n'
            )
        else:  # factor_analysis
            imports.append("from sklearn.decomposition import FactorAnalysis")
            fit = scale + (
                "model = FactorAnalysis(n_components=n_comp, random_state=42)\n"
                "embedding = model.fit_transform(X_scaled)\n"
                'print(f"Log-Likelihood: {model.score(X_scaled):.3f}")\n'
            )
    body = f'''
features = {cfg["feature_cols"]!r}
X = SimpleImputer(strategy="median").fit_transform(df[features])
n_comp = {n_comp}

{fit}
for i in range(embedding.shape[1]):
    df[f"component_{{i + 1}}"] = embedding[:, i]
'''
    return imports, body


def _body_anomaly(model_id: str, cfg: Dict[str, Any], p: Dict[str, Any]) -> Tuple[List[str], str]:
    imports = ["import numpy as np", "from sklearn.impute import SimpleImputer", "from sklearn.preprocessing import StandardScaler"]
    if model_id == "isolation_forest":
        imports.append("from sklearn.ensemble import IsolationForest")
        fit = (
            f"model = IsolationForest(contamination={p['contamination']!r}, random_state=42)\n"
            "preds = model.fit_predict(X_scaled)\n"
            "scores = -model.score_samples(X_scaled)\n"
        )
    elif model_id == "local_outlier_factor":
        imports.append("from sklearn.neighbors import LocalOutlierFactor")
        fit = (
            f"model = LocalOutlierFactor(n_neighbors=min({p['n_neighbors']!r}, max(2, len(df) - 1)), contamination={p['contamination']!r})\n"
            "preds = model.fit_predict(X_scaled)\n"
            "scores = -model.negative_outlier_factor_\n"
        )
    elif model_id == "one_class_svm":
        imports.append("from sklearn.svm import OneClassSVM")
        fit = (
            f'model = OneClassSVM(nu={p["nu"]!r}, kernel="rbf", gamma="scale")\n'
            "preds = model.fit_predict(X_scaled)\n"
            "scores = -model.decision_function(X_scaled)\n"
        )
    else:  # elliptic_envelope
        imports.append("from sklearn.covariance import EllipticEnvelope")
        fit = (
            f"model = EllipticEnvelope(contamination={p['contamination']!r}, random_state=42)\n"
            "preds = model.fit_predict(X_scaled)\n"
            "scores = -model.decision_function(X_scaled)\n"
        )
    body = f'''
features = {cfg["feature_cols"]!r}
X = SimpleImputer(strategy="median").fit_transform(df[features])
X_scaled = StandardScaler().fit_transform(X)

{fit}
print(f"Anomalies Flagged: {{int(np.sum(preds == -1))}}")
df["anomaly_flag"] = np.where(preds == -1, "Anomaly", "Normal")
df["anomaly_score"] = scores
'''
    return imports, body


def _body_time_series(model_id: str, cfg: Dict[str, Any], p: Dict[str, Any]) -> Tuple[List[str], str]:
    imports = ["import numpy as np"]
    prep = f'''
date_col = {cfg["date_col"]!r}
target = {cfg["target_col"]!r}

ts = df[[date_col, target]].copy()
ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
ts[target] = pd.to_numeric(ts[target], errors="coerce")
ts = ts.dropna().sort_values(date_col).reset_index(drop=True)
# Duplicate timestamps are averaged, then the series is kept in chronological order
ts = ts.groupby(date_col, as_index=False)[target].mean().sort_values(date_col).reset_index(drop=True)
y = ts[target].values.astype(float)
'''
    if model_id == "seasonal_decomposition":
        imports.append("from statsmodels.tsa.seasonal import seasonal_decompose")
        body = prep + f'''
period = min({p["period"]!r}, max(2, len(y) // 2))
result = seasonal_decompose(pd.Series(y), model="additive", period=period, extrapolate_trend=period)
print(f"Period Used: {{period}}")
ts["trend"], ts["seasonal"], ts["residual"] = result.trend.values, result.seasonal.values, result.resid.values
'''
        return imports, body

    imports.append("from sklearn.metrics import mean_absolute_error, mean_squared_error")
    split = f'''
horizon = min({p["horizon"]!r}, max(1, len(y) // 3))
holdout_n = min(horizon, max(2, len(y) // 5))
# Chronological holdout: the most recent points are the test set (no shuffling)
train_y, test_y = y[:-holdout_n], y[-holdout_n:]
'''
    if model_id == "holt_winters":
        imports.append("from statsmodels.tsa.holtwinters import ExponentialSmoothing")
        fit = f'''
sp = {p["seasonal_periods"]!r}
seasonal = "add" if (sp >= 2 and len(train_y) >= 2 * sp) else None


def make_model(series):
    return ExponentialSmoothing(series, trend="add", seasonal=seasonal, seasonal_periods=sp if seasonal else None).fit(optimized=True)


val_pred = make_model(train_y).forecast(holdout_n)
future = make_model(y).forecast(horizon)
'''
    elif model_id in ("arima", "sarima"):
        imports.append("from statsmodels.tsa.statespace.sarimax import SARIMAX")
        if model_id == "arima":
            order = f"order=({p['p']!r}, {p['d']!r}, {p['q']!r})"
            pre_fit = ""
        else:
            order = "order=(1, 1, 1), seasonal_order=(1, 0, 1, sp)"
            pre_fit = f"sp = min({p['seasonal_period']!r}, max(2, len(train_y) // 3))\n"
        fit = f'''
{pre_fit}

def make_model(series):
    return SARIMAX(series, {order}, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)


val_pred = np.asarray(make_model(train_y).forecast(holdout_n))
forecast = make_model(y).get_forecast(steps=horizon)
future = np.asarray(forecast.predicted_mean)
ci = np.asarray(forecast.conf_int(alpha=0.05))
'''
    else:  # lag_ml_forecaster
        imports.append("from sklearn.ensemble import GradientBoostingRegressor")
        fit = f'''
n_lags = min({p["n_lags"]!r}, max(2, len(train_y) - 4))


def make_lags(arr, k):
    X_l = [arr[i - k: i] for i in range(k, len(arr))]
    return np.asarray(X_l), np.asarray(arr[k:])


def recursive_forecast(model, history, steps, k):
    buf = list(history[-k:])
    preds = []
    for _ in range(steps):
        nxt = float(model.predict(np.asarray(buf[-k:]).reshape(1, -1))[0])
        preds.append(nxt)
        buf.append(nxt)
    return np.asarray(preds)


val_pred = recursive_forecast(GradientBoostingRegressor(random_state=42).fit(*make_lags(train_y, n_lags)), train_y, holdout_n, n_lags)
future = recursive_forecast(GradientBoostingRegressor(random_state=42).fit(*make_lags(y, n_lags)), y, horizon, n_lags)
'''
    body = prep + split + fit + '''
mape = np.mean(np.abs((test_y - val_pred) / np.where(np.abs(test_y) < 1e-9, 1.0, np.abs(test_y)))) * 100.0
print(f"Holdout RMSE: {np.sqrt(mean_squared_error(test_y, val_pred)):.3f}")
print(f"Holdout MAE: {mean_absolute_error(test_y, val_pred):.3f}")
print(f"Holdout MAPE (%): {mape:.2f}")
print("Forecast:", np.round(future, 3).tolist())
'''
    return imports, body


def _body_statistical(model_id: str, cfg: Dict[str, Any], p: Dict[str, Any], profile: Dict[str, Any]) -> Tuple[List[str], str]:
    imports = ["import numpy as np", "from scipy import stats"]
    if model_id == "descriptive_normality":
        cols = [c for c in profile["numeric_cols"] if c not in profile["id_like_cols"]][:15]
        body = f'''
for col in {cols!r}:
    s = df[col].dropna().astype(float)
    if len(s) < 3:
        continue
    p_value = stats.shapiro(s.sample(min(len(s), 500), random_state=42))[1] if s.std() > 0 else 1.0
    print(f"{{col}}: mean={{s.mean():.3f}} skew={{s.skew():.3f}} Shapiro-Wilk p={{p_value:.4f}} normal={{p_value >= 0.05}}")
'''
    elif model_id == "correlation_analysis":
        cols = [c for c in profile["numeric_cols"] if c not in profile["id_like_cols"] and c not in profile["constant_cols"]][:12]
        body = f'''
columns = {cols!r}
method = {p["method"]!r}
print(df[columns].corr(method=method).round(4))
'''
    elif model_id == "ttest_mannwhitney":
        body = f'''
target, group_col, alpha = {cfg["target_col"]!r}, {cfg["group_col"]!r}, {p["alpha"]!r}
sub = df[[group_col, target]].dropna()
groups = sub[group_col].astype(str).unique().tolist()
g1 = sub[sub[group_col].astype(str) == groups[0]][target].astype(float).values
g2 = sub[sub[group_col].astype(str) == groups[1]][target].astype(float).values
t_stat, t_p = stats.ttest_ind(g1, g2, equal_var=False)
u_stat, u_p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
print(f"Welch t-statistic: {{t_stat:.4f}}")
print(f"Welch p-value: {{t_p:.5f}}")
print(f"Mann-Whitney U p-value: {{u_p:.5f}}")
print("Significant:", t_p < alpha)
'''
    elif model_id == "anova_kruskal":
        body = f'''
target, group_col, alpha = {cfg["target_col"]!r}, {cfg["group_col"]!r}, {p["alpha"]!r}
sub = df[[group_col, target]].dropna()
arrays = [grp[target].astype(float).values for _, grp in sub.groupby(group_col) if len(grp) >= 2]
f_stat, f_p = stats.f_oneway(*arrays)
h_stat, h_p = stats.kruskal(*arrays)
print(f"ANOVA F-statistic: {{f_stat:.4f}}")
print(f"ANOVA p-value: {{f_p:.5f}}")
print(f"Kruskal-Wallis p-value: {{h_p:.5f}}")
print("Significant:", f_p < alpha)
'''
    elif model_id == "chi_square_test":
        body = f'''
col_1, col_2, alpha = {cfg["cat_col_1"]!r}, {cfg["cat_col_2"]!r}, {p["alpha"]!r}
table = pd.crosstab(df[col_1].astype(str), df[col_2].astype(str))
chi2, p_value, dof, _ = stats.chi2_contingency(table)
print(table)
print(f"Chi-Square Statistic: {{chi2:.4f}}")
print(f"p-value: {{p_value:.5f}}")
print(f"Degrees of Freedom: {{dof}}")
print("Associated:", p_value < alpha)
'''
    else:  # ols_econometrics
        imports = ["import statsmodels.api as sm"]
        body = f'''
target = {cfg["target_col"]!r}
features = {cfg["feature_cols"]!r}
sub = df[features + [target]].dropna()
ols = sm.OLS(sub[target].astype(float), sm.add_constant(sub[features].astype(float))).fit()
print(ols.summary())
print(f"R²: {{ols.rsquared:.4f}}")
print(f"Adjusted R²: {{ols.rsquared_adj:.4f}}")
'''
    return imports, body


def _body_nlp(model_id: str, cfg: Dict[str, Any], p: Dict[str, Any]) -> Tuple[List[str], str]:
    imports = ["import numpy as np"]
    head = f'''
text_col = {cfg["text_col"]!r}
docs = df[text_col].fillna("").astype(str).tolist()
'''
    if model_id == "tfidf_analysis":
        imports.append("from sklearn.feature_extraction.text import TfidfVectorizer")
        body = head + f'''
vec = TfidfVectorizer(stop_words="english", max_features=500, ngram_range=(1, 2))
matrix = vec.fit_transform(docs)
vocab = vec.get_feature_names_out()
mean_scores = np.asarray(matrix.mean(axis=0)).ravel()
for i in np.argsort(mean_scores)[::-1][:{p["top_n"]!r}]:
    print(f"{{vocab[i]}}: {{mean_scores[i]:.5f}}")
'''
    elif model_id in ("lda_topic_modeling", "nmf_topic_modeling"):
        if model_id == "lda_topic_modeling":
            imports += ["from sklearn.feature_extraction.text import CountVectorizer", "from sklearn.decomposition import LatentDirichletAllocation"]
            fit = (
                'vec = CountVectorizer(stop_words="english", max_features=400, min_df=1)\n'
                "model = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=20)\n"
            )
        else:
            imports += ["from sklearn.feature_extraction.text import TfidfVectorizer", "from sklearn.decomposition import NMF"]
            fit = (
                'vec = TfidfVectorizer(stop_words="english", max_features=400, min_df=1)\n'
                "model = NMF(n_components=n_topics, random_state=42, max_iter=400)\n"
            )
        body = head + f'''
n_topics = min({p["n_topics"]!r}, max(2, len(docs) - 1))
{fit}doc_topics = model.fit_transform(vec.fit_transform(docs))
vocab = vec.get_feature_names_out()
for t, comp in enumerate(model.components_):
    print(f"Topic {{t + 1}}:", ", ".join(vocab[i] for i in np.argsort(comp)[::-1][:8]))
df["dominant_topic"] = [f"Topic {{int(t) + 1}}" for t in np.argmax(doc_topics, axis=1)]
'''
    elif model_id == "text_clustering":
        imports += [
            "from sklearn.feature_extraction.text import TfidfVectorizer",
            "from sklearn.cluster import KMeans",
            "from sklearn.metrics import silhouette_score",
        ]
        body = head + f'''
k = min({p["n_clusters"]!r}, max(2, len(docs) - 1))
X = TfidfVectorizer(stop_words="english", max_features=500).fit_transform(docs)
labels = KMeans(n_clusters=k, random_state=42, n_init="auto").fit_predict(X)
if 2 <= len(set(labels)) < len(docs):
    print(f"Silhouette Score: {{silhouette_score(X, labels):.4f}}")
df["text_cluster"] = [f"Cluster {{int(l)}}" for l in labels]
'''
    else:  # text_classification
        imports += [
            "from sklearn.feature_extraction.text import TfidfVectorizer",
            "from sklearn.linear_model import LogisticRegression",
            "from sklearn.metrics import accuracy_score, f1_score",
            "from sklearn.model_selection import train_test_split",
            "from sklearn.pipeline import Pipeline",
            "from sklearn.preprocessing import LabelEncoder",
        ]
        body = f'''
text_col, target = {cfg["text_col"]!r}, {cfg["target_col"]!r}
work = df[[text_col, target]].dropna().copy()
X_text = work[text_col].astype(str)
le = LabelEncoder()
y = le.fit_transform(work[target].astype(str))
stratify = y if pd.Series(y).value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(X_text, y, test_size={p["test_size"]!r}, random_state=42, stratify=stratify)

# The TF-IDF vocabulary is learned from the training documents only
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_features=1000, ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
])
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
print(f"Test Accuracy: {{accuracy_score(y_test, y_pred):.4f}}")
print(f"Weighted F1: {{f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}}")
'''
    return imports, body


def _body_association(model_id: str, cfg: Dict[str, Any], p: Dict[str, Any], profile: Dict[str, Any]) -> Tuple[List[str], str]:
    func = "apriori" if model_id == "apriori_rules" else "fpgrowth"
    imports = [f"from mlxtend.frequent_patterns import {func}, association_rules"]
    if len(profile["binary_cols"]) >= 3:
        bcols = [c for c in profile["binary_cols"] if c not in profile["constant_cols"]]
        basket = f'''
item_cols = {bcols!r}
basket = df[item_cols].fillna(0).astype(float).gt(0)
'''
    else:
        basket = f'''
items_col = {profile["transaction_list_cols"][0]!r}
item_lists = df[items_col].dropna().astype(str).apply(lambda s: [x.strip() for x in s.replace(";", ",").split(",") if x.strip()])
all_items = sorted({{item for row in item_lists for item in row}})
basket = pd.DataFrame([{{it: (it in row) for it in all_items}} for row in item_lists], dtype=bool)
'''
    body = basket + f'''
frequent = {func}(basket, min_support={p["min_support"]!r}, use_colnames=True)
rules = association_rules(frequent, metric="confidence", min_threshold={p["min_confidence"]!r})
rules = rules.sort_values(["lift", "confidence"], ascending=False)
print(f"Frequent Itemsets: {{len(frequent)}}")
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(20))
'''
    return imports, body


def _body_survival(model_id: str, cfg: Dict[str, Any], p: Dict[str, Any], profile: Dict[str, Any]) -> Tuple[List[str], str]:
    head = f'''
duration_col, event_col = {cfg["duration_col"]!r}, {cfg["event_col"]!r}
sub = df.dropna(subset=[duration_col, event_col]).copy()
'''
    if model_id == "kaplan_meier":
        imports = ["from lifelines import KaplanMeierFitter"]
        body = head + '''
kmf = KaplanMeierFitter()
kmf.fit(sub[duration_col].astype(float), event_observed=sub[event_col].astype(int), label="Overall Survival")
print("Median Survival Time:", kmf.median_survival_time_)
print(kmf.survival_function_.tail())
'''
    else:
        imports = ["from lifelines import CoxPHFitter"]
        dur, evt = cfg["duration_col"], cfg["event_col"]
        covs = [c for c in profile["numeric_cols"] if c not in (dur, evt) and c not in profile["constant_cols"] and c not in profile["id_like_cols"]]
        body = head + f'''
covariates = {covs!r}
cox_df = sub[covariates + [duration_col, event_col]].dropna()
cph = CoxPHFitter(penalizer={p["penalizer"]!r})
cph.fit(cox_df, duration_col=duration_col, event_col=event_col)
cph.print_summary()
print(f"Concordance Index (C-index): {{cph.concordance_index_:.4f}}")
'''
    return imports, body


def _body_automl(model_id: str, cfg: Dict[str, Any], p: Dict[str, Any]) -> Tuple[List[str], str]:
    common = PREPROCESSOR_IMPORTS + [
        "import numpy as np",
        "from sklearn.model_selection import cross_val_score, train_test_split",
        "from sklearn.preprocessing import StandardScaler",
        "from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier",
        "from xgboost import XGBRegressor, XGBClassifier",
    ]
    head = PREPROCESSOR_FN + f'''
target = {cfg["target_col"]!r}
features = {cfg["feature_cols"]!r}
work = df[features + [target]].dropna(subset=[target]).copy()
cv_folds = min({p["cv_folds"]!r}, max(2, len(work) // 6))
'''
    if model_id == "automl_regression":
        imports = common + [
            "from sklearn.ensemble import RandomForestRegressor",
            "from sklearn.linear_model import Lasso, LinearRegression, Ridge",
            "from sklearn.metrics import r2_score",
            "from sklearn.model_selection import KFold",
            "from sklearn.svm import SVR",
        ]
        body = head + f'''
X, y = work[features], work[target].astype(float)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size={p["test_size"]!r}, random_state=42)
candidates = [
    ("Linear Regression", LinearRegression()),
    ("Ridge Regression", Ridge(alpha=1.0)),
    ("Lasso Regression", Lasso(alpha=0.1, max_iter=3000)),
    ("Decision Tree", DecisionTreeRegressor(max_depth=6, random_state=42)),
    ("Random Forest", RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=-1)),
    ("XGBoost", XGBRegressor(n_estimators=80, max_depth=5, random_state=42, verbosity=0)),
    ("SVR (RBF)", SVR(C=10.0)),
]
cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
leaderboard = []
for name, est in candidates:
    pipe = Pipeline([("pre", build_preprocessor(X_train, StandardScaler())), ("model", est)])
    # Preprocessing is refitted inside every CV fold; the test set is never touched here
    cv_r2 = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")))
    pipe.fit(X_train, y_train)
    leaderboard.append((cv_r2, r2_score(y_test, pipe.predict(X_test)), name))
leaderboard.sort(reverse=True)
for cv_r2, test_r2, name in leaderboard:
    print(f"{{name}}: CV R²={{cv_r2:.4f}} Test R²={{test_r2:.4f}}")
print("Winning Model:", leaderboard[0][2])
print(f"Winner CV R²: {{leaderboard[0][0]:.4f}}")
'''
    else:
        imports = common + [
            "from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier",
            "from sklearn.linear_model import LogisticRegression",
            "from sklearn.metrics import accuracy_score, f1_score",
            "from sklearn.model_selection import StratifiedKFold",
            "from sklearn.naive_bayes import GaussianNB",
            "from sklearn.preprocessing import LabelEncoder",
            "from sklearn.svm import SVC",
        ]
        body = head + f'''
X = work[features]
le = LabelEncoder()
y = le.fit_transform(work[target].astype(str))
stratify = y if pd.Series(y).value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size={p["test_size"]!r}, random_state=42, stratify=stratify)
cv_n = min(cv_folds, max(2, int(pd.Series(y_train).value_counts().min())))
candidates = [
    ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
    ("Gaussian Naive Bayes", GaussianNB()),
    ("Decision Tree", DecisionTreeClassifier(max_depth=6, random_state=42)),
    ("Random Forest", RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=-1)),
    ("Extra Trees", ExtraTreesClassifier(n_estimators=80, random_state=42, n_jobs=-1)),
    ("XGBoost", XGBClassifier(n_estimators=80, max_depth=5, random_state=42, eval_metric="logloss", verbosity=0)),
    ("SVM (RBF)", SVC(random_state=42)),
]
cv = StratifiedKFold(n_splits=cv_n, shuffle=True, random_state=42)
leaderboard = []
for name, est in candidates:
    pipe = Pipeline([("pre", build_preprocessor(X_train, StandardScaler())), ("model", est)])
    cv_f1 = float(np.mean(cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_weighted")))
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    leaderboard.append((cv_f1, accuracy_score(y_test, preds), name))
leaderboard.sort(reverse=True)
for cv_f1, test_acc, name in leaderboard:
    print(f"{{name}}: CV F1={{cv_f1:.4f}} Test Accuracy={{test_acc:.4f}}")
print("Winning Model:", leaderboard[0][2])
print(f"Winner CV F1: {{leaderboard[0][0]:.4f}}")
'''
    return imports, body


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def generate_python_code(
    model_id: str,
    filename: str,
    config: Dict[str, Any],
    params: Dict[str, Any],
    profile: Dict[str, Any],
    source: Optional[Dict[str, Any]] = None,
) -> str:
    """Return a runnable script that reproduces the run described by these arguments."""
    meta = MODELS_BY_ID[model_id]
    cat = meta["category"]
    load_imports, load_code = _loader(filename, source or {})

    if cat == "regression":
        imports, body = _body_regression(model_id, config, params)
    elif cat == "classification":
        imports, body = _body_classification(model_id, config, params)
    elif cat == "clustering":
        imports, body = _body_clustering(model_id, config, params)
    elif cat == "dimensionality_reduction":
        imports, body = _body_dim_reduction(model_id, config, params)
    elif cat == "anomaly_detection":
        imports, body = _body_anomaly(model_id, config, params)
    elif cat == "time_series":
        imports, body = _body_time_series(model_id, config, params)
    elif cat == "statistical_econometrics":
        imports, body = _body_statistical(model_id, config, params, profile)
    elif cat == "nlp":
        imports, body = _body_nlp(model_id, config, params)
    elif cat == "association_rules":
        imports, body = _body_association(model_id, config, params, profile)
    elif cat == "survival_analysis":
        imports, body = _body_survival(model_id, config, params, profile)
    elif cat == "automl":
        imports, body = _body_automl(model_id, config, params)
    else:
        raise ValueError(f"No code generator for category {cat!r}")

    # Deduplicate imports, keeping order; split multi-line entries
    seen: List[str] = []
    for line in ["import pandas as pd"] + load_imports + imports:
        for part in line.split("\n"):
            if part and part not in seen:
                seen.append(part)

    header = (
        f'"""Reproducible pipeline generated by StrataForge: {meta["name"]}.\n'
        "\n"
        "Re-creates the run with the same columns, parameters and random seeds.\n"
        "Download the reproducibility bundle (.zip) to get this script together with its data,\n"
        "then run it from the unzipped folder: python pipeline.py\n"
        '"""\n'
    )
    params_line = f"# Parameters used: {params!r}\n"
    return header + "\n".join(seen) + "\n\n" + params_line + load_code + body
