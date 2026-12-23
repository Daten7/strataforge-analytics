"""Comprehensive end-to-end test suite covering file/content validation,
Python/pandas AST inspection, global & per-model compatibility,
all 11 model classifications, multi-format downloads, and session erasure.
"""

from __future__ import annotations

import io
import json
import sqlite3
import tempfile

import pandas as pd
import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient

import os

# Use a throwaway accounts database for the test run (must be set before app import)
os.environ.setdefault("STRATAFORGE_AUTH_DB", os.path.join(tempfile.mkdtemp(prefix="sf_auth_"), "auth.db"))
# The suite runs far more models per minute than a person would; per-account rate
# limits are exercised by their own tests below
os.environ.setdefault("STRATAFORGE_PROJECTS_DIR", tempfile.mkdtemp(prefix="sf_projects_"))
os.environ.setdefault("STRATAFORGE_ENCRYPTION_KEY", "5f" * 32)
os.environ.setdefault("STRATAFORGE_RUNS_PER_MINUTE", "100000")
os.environ.setdefault("STRATAFORGE_UPLOADS_PER_MINUTE", "100000")
os.environ.setdefault("STRATAFORGE_CONCURRENT_RUNS_PER_USER", "100")

from app.main import AUTH, app  # noqa: E402

TEST_PASSWORD = "correct horse battery staple"


def signed_in_client(username: str, role: str = "user") -> TestClient:
    """A TestClient signed in as ``username`` (created on first use)."""
    if AUTH.get_user(username) is None:
        AUTH.create_user(username, TEST_PASSWORD, role=role)
    c = TestClient(app)
    r = c.post("/api/auth/login", json={"username": username, "password": TEST_PASSWORD})
    assert r.status_code == 200, r.text
    return c


client = signed_in_client("tester", role="admin")


def test_meta_catalog_and_governance():
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    meta = client.get("/api/meta")
    assert meta.status_code == 200
    assert len(meta.json()["samples"]) >= 7

    cat = client.get("/api/catalog")
    assert cat.status_code == 200
    cat_data = cat.json()
    assert cat_data["total_categories"] == 11
    assert cat_data["total_models"] == 62

    gov = client.get("/api/governance")
    assert gov.status_code == 200
    assert len(gov.json()["sections"]) == 4
    assert len(gov.json()["literature_references"]) >= 6


def test_security_and_content_validation_rejections():
    # 1. Blocked unsafe .pkl
    r = client.post("/api/upload", files={"file": ("model.pkl", b"\x80\x04\x95fake", "application/octet-stream")})
    assert r.status_code == 200
    assert r.json()["valid"] is False
    assert r.json()["eligibility"]["can_apply_to_any_model"] is False

    # 2. Executable disguised as .csv
    r = client.post("/api/upload", files={"file": ("spoof.csv", b"MZ\x90\x00binarypayload", "text/csv")})
    assert r.json()["valid"] is False

    # 3. Plain text disguised as .xlsx
    r = client.post("/api/upload", files={"file": ("fake.xlsx", b"a,b,c\n1,2,3\n", "application/vnd.ms-excel")})
    assert r.json()["valid"] is False

    # 4. HTML error page disguised as .csv
    r = client.post("/api/upload", files={"file": ("page.csv", b"<!DOCTYPE html><html><body>Error</body></html>", "text/csv")})
    assert r.json()["valid"] is False

    # 5. Empty file
    r = client.post("/api/upload", files={"file": ("empty.csv", b"", "text/csv")})
    assert r.json()["valid"] is False


def test_multiformat_ingestion_excel_json_parquet_docx_sqlite_and_pandas_py():
    df = pd.DataFrame({
        "x1": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
        "x2": [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37],
        "email": [f"user{i}@example.com" for i in range(12)],
        "y": [15, 29, 44, 60, 74, 92, 108, 121, 139, 155, 170, 184],
    })

    # Excel (.xlsx) with PII check
    buf_xl = io.BytesIO()
    with pd.ExcelWriter(buf_xl, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Primary", index=False)
        df.head(5).to_excel(writer, sheet_name="Summary", index=False)
    r = client.post("/api/upload", files={"file": ("multi.xlsx", buf_xl.getvalue())})
    d = r.json()
    assert d["valid"] is True
    assert d["available_sheets"] == ["Primary", "Summary"]
    assert len(d["profile"]["pii_findings"]) >= 1  # email detected!

    # Parquet (.parquet)
    buf_pq = io.BytesIO()
    df.to_parquet(buf_pq, index=False)
    r = client.post("/api/upload", files={"file": ("data.parquet", buf_pq.getvalue())})
    assert r.json()["valid"] is True

    # JSON (.json)
    r = client.post("/api/upload", files={"file": ("records.json", df.to_json(orient="records").encode())})
    assert r.json()["valid"] is True

    # Word Document (.docx) with both table and paragraphs + mode switch
    doc = DocxDocument()
    doc.add_paragraph("Machine learning data validation prevents downstream data cascades in high-stakes healthcare.")
    doc.add_paragraph("Preventing data leakage requires fitting scalers strictly inside training folds.")
    doc.add_paragraph("Standardized model cards improve transparency and accountability for practitioners.")
    doc.add_paragraph("Time series forecasting must respect chronological ordering to avoid future leakage.")
    tbl = doc.add_table(rows=6, cols=3)
    headers = ["area", "rooms", "price"]
    for i, h in enumerate(headers):
        tbl.cell(0, i).text = h
    for r_i in range(1, 6):
        tbl.cell(r_i, 0).text = str(1000 + r_i * 200)
        tbl.cell(r_i, 1).text = str(r_i + 1)
        tbl.cell(r_i, 2).text = str(200000 + r_i * 35000)
    buf_doc = io.BytesIO()
    doc.save(buf_doc)
    r = client.post("/api/upload", files={"file": ("report.docx", buf_doc.getvalue())})
    dd = r.json()
    assert dd["valid"] is True
    assert dd["docx_mode_used"] == "table"
    r_txt = client.post(f"/api/datasets/{dd['dataset_id']}/reparse?docx_mode=text")
    assert r_txt.json()["modality"] == "text"

    # SQLite (.sqlite) — use TemporaryDirectory so file handles are released cleanly on Windows
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = f"{tmpdir}/lab.sqlite"
        conn = sqlite3.connect(db_path)
        try:
            df.to_sql("measurements", conn, index=False)
        finally:
            conn.close()
        with open(db_path, "rb") as f:
            r = client.post("/api/upload", files={"file": ("lab.sqlite", f.read())})
        assert r.json()["valid"] is True

    # Python/pandas (.py) — inline literal extraction succeeds; external read_csv rejected cleanly
    r_py = client.post("/api/samples/pandas_script_sample")
    assert r_py.json()["valid"] is True
    assert r_py.json()["language_info"]["extracted_inline_dataframe"] is True

    bad_py = b"import pandas as pd\ndf = pd.read_csv('local_only.csv')\n"
    r_bad_py = client.post("/api/upload", files={"file": ("loader.py", bad_py)})
    assert r_bad_py.json()["valid"] is False


def test_per_model_contract_validation():
    # Load housing regression dataset (no date col, continuous target)
    ds = client.post("/api/samples/housing_regression").json()
    ds_id = ds["dataset_id"]

    # ARIMA must be incompatible (no datetime col)
    v_arima = client.post("/api/validate-model", json={"dataset_id": ds_id, "model_id": "arima"}).json()
    assert v_arima["compatible"] is False

    # Logistic regression on continuous sale_price_usd must be incompatible
    v_log = client.post(
        "/api/validate-model",
        json={"dataset_id": ds_id, "model_id": "logistic_regression", "config": {"target_col": "sale_price_usd"}},
    ).json()
    assert v_log["compatible"] is False

    # Random forest regressor on sale_price_usd must be ready
    v_rf = client.post(
        "/api/validate-model",
        json={"dataset_id": ds_id, "model_id": "random_forest_regressor", "config": {"target_col": "sale_price_usd"}},
    ).json()
    assert v_rf["compatible"] is True


def test_execution_across_all_11_classifications_and_downloads():
    # 1. Regression + 3. Clustering + 4. Dim Reduction + 5. Anomaly + 7. Stats/OLS + 11. AutoML Reg
    housing = client.post("/api/samples/housing_regression").json()["dataset_id"]
    for mid in [
        "linear_regression",
        "ridge_regression",
        "xgboost_regressor",
        "lightgbm_regressor",
        "poisson_regressor",
        "kmeans_clustering",
        "dbscan_clustering",
        "gmm_clustering",
        "pca",
        "nmf_reduction",
        "tsne",
        "isolation_forest",
        "local_outlier_factor",
        "descriptive_normality",
        "correlation_analysis",
        "ols_econometrics",
        "automl_regression",
    ]:
        r = client.post("/api/run", json={"dataset_id": housing, "model_id": mid})
        assert r.status_code == 200, f"Failed {mid}: {r.text}"
        body = r.json()
        assert "metrics" in body and len(body["metrics"]) > 0
        assert "model_card" in body and "leakage_audit" in body

    # Test all 5 downloads on last regression run
    last_run_id = r.json()["run_id"]
    for fmt in ["csv", "json", "html", "modelcard", "python"]:
        dl = client.get(f"/api/runs/{last_run_id}/download/{fmt}")
        assert dl.status_code == 200, f"Download failed for {fmt}"
        assert len(dl.content) > 50

    # 2. Classification + 7. T-Test / ANOVA / Chi-Square + 11. AutoML Classification
    churn = client.post("/api/samples/customer_churn").json()["dataset_id"]
    for mid in [
        "logistic_regression",
        "random_forest_classifier",
        "xgboost_classifier",
        "lightgbm_classifier",
        "svm_classifier",
        "multinomial_nb",
        "ttest_mannwhitney",
        "anova_kruskal",
        "chi_square_test",
        "automl_classification",
    ]:
        r = client.post("/api/run", json={"dataset_id": churn, "model_id": mid})
        assert r.status_code == 200, f"Failed {mid}: {r.text}"

    # 6. Time Series
    ts = client.post("/api/samples/retail_timeseries").json()["dataset_id"]
    for mid in ["seasonal_decomposition", "holt_winters", "arima", "sarima", "lag_ml_forecaster"]:
        r = client.post("/api/run", json={"dataset_id": ts, "model_id": mid})
        assert r.status_code == 200, f"Failed {mid}: {r.text}"

    # 8. NLP & Text Analytics
    nlp = client.post("/api/samples/research_abstracts_nlp").json()["dataset_id"]
    for mid in ["tfidf_analysis", "lda_topic_modeling", "nmf_topic_modeling", "text_clustering", "text_classification"]:
        r = client.post("/api/run", json={"dataset_id": nlp, "model_id": mid})
        assert r.status_code == 200, f"Failed {mid}: {r.text}"

    # 9. Association Rules
    basket = client.post("/api/samples/market_basket").json()["dataset_id"]
    for mid in ["apriori_rules", "fpgrowth_rules"]:
        r = client.post("/api/run", json={"dataset_id": basket, "model_id": mid})
        assert r.status_code == 200, f"Failed {mid}: {r.text}"

    # 10. Survival Analysis
    surv = client.post("/api/samples/clinical_survival").json()["dataset_id"]
    for mid in ["kaplan_meier", "cox_ph"]:
        r = client.post("/api/run", json={"dataset_id": surv, "model_id": mid})
        assert r.status_code == 200, f"Failed {mid}: {r.text}"

    # Session Purge (Right to Erasure)
    purge = client.delete("/api/session/purge")
    assert purge.status_code == 200
    assert purge.json()["purged"] is True
    assert client.get(f"/api/runs/{last_run_id}/download/csv").status_code == 404


def test_target_excluded_from_features_and_empty_sqlite_rejected():
    # Passing target_col inside feature_cols must never crash or leak target into features
    housing = client.post("/api/samples/housing_regression").json()
    ds_id = housing["dataset_id"]
    r = client.post(
        "/api/run",
        json={
            "dataset_id": ds_id,
            "model_id": "linear_regression",
            "config": {
                "target_col": "sale_price_usd",
                "feature_cols": ["sale_price_usd", "floor_area_sqft", "bedrooms"],
            },
        },
    )
    assert r.status_code == 200, r.text
    assert "sale_price_usd" not in r.json()["config_used"]["feature_cols"]

    # Empty SQLite database (no user tables) must fail cleanly without leaking/locking temp files
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = f"{tmpdir}/empty.sqlite"
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("CREATE TABLE _tmp (id INTEGER)")
            conn.execute("DROP TABLE _tmp")
            conn.commit()
        finally:
            conn.close()
        with open(db_path, "rb") as f:
            r_empty = client.post("/api/upload", files={"file": ("empty.sqlite", f.read())})
        assert r_empty.status_code == 200
        assert r_empty.json()["valid"] is False


# ---------------------------------------------------------------------------
# Regression tests: eligibility must match execution, inputs must be validated,
# and the exported Python script must be safe and actually reproduce the run.
# ---------------------------------------------------------------------------

import ast
import os
import re
import subprocess
import sys

import numpy as np

from app.samples import generate_sample_bytes


def _upload_df(df: pd.DataFrame, name: str = "data.csv") -> dict:
    r = client.post("/api/upload", files={"file": (name, df.to_csv(index=False).encode())})
    assert r.status_code == 200
    return r.json()


def _assert_every_ready_model_runs(upload: dict) -> None:
    for mid, verdict in upload["eligibility"]["models"].items():
        if verdict["compatible"]:
            r = client.post("/api/run", json={"dataset_id": upload["dataset_id"], "model_id": mid})
            assert r.status_code == 200, f"{mid} was reported ready but failed: {r.text}"


def test_ttest_not_ready_when_only_group_candidate_is_the_target():
    # 'flag' is the only numeric column (so it becomes the default target) and the only
    # two-group column; the codes are all unique (ID-like). No valid group column remains.
    df = pd.DataFrame({"code": [f"K{i:03d}" for i in range(30)], "flag": [0, 1] * 15})
    up = _upload_df(df)
    assert up["eligibility"]["models"]["ttest_mannwhitney"]["compatible"] is False
    r = client.post("/api/run", json={"dataset_id": up["dataset_id"], "model_id": "ttest_mannwhitney"})
    assert r.status_code == 400

    # Explicitly choosing the target as the grouping column is rejected too
    v = client.post(
        "/api/validate-model",
        json={"dataset_id": up["dataset_id"], "model_id": "ttest_mannwhitney", "config": {"target_col": "flag", "group_col": "flag"}},
    ).json()
    assert v["compatible"] is False


def test_european_decimal_comma_csv_is_numeric_and_eligibility_is_accurate():
    raw = ("v1;v2;v3\n" + "\n".join(f"{i},5;{i * 2},1;{i % 2}" for i in range(30))).encode()
    up = client.post("/api/upload", files={"file": ("eu.csv", raw)}).json()
    assert up["valid"] is True
    numeric = up["profile"]["numeric_cols"]
    assert {"v1", "v2", "v3"} <= set(numeric)
    assert up["preview"]["rows"][1]["v1"] == 1.5
    _assert_every_ready_model_runs(up)

    # A file whose values already use '.' decimals must not be reinterpreted
    mixed = client.post("/api/upload", files={"file": ("m.csv", b"a;b\n1.5;x\n3.5;y\n7.5;z\n")}).json()
    assert [r["a"] for r in mixed["preview"]["rows"]] == [1.5, 3.5, 7.5]


def test_parameters_outside_catalog_bounds_are_rejected():
    ds = client.post("/api/samples/housing_regression").json()["dataset_id"]
    for model_id, params in [
        ("random_forest_regressor", {"n_estimators": 10_000_000}),
        ("random_forest_regressor", {"n_estimators": -5}),
        ("ridge_regression", {"test_size": 1.5}),
        ("ridge_regression", {"alpha": "abc"}),
        ("ridge_regression", {"alpha": "nan"}),
        ("ridge_regression", {"alpha": "inf"}),
        ("correlation_analysis", {"method": "not-a-method"}),
    ]:
        r = client.post("/api/run", json={"dataset_id": ds, "model_id": model_id, "params": params})
        assert r.status_code == 400, f"{model_id} {params}: {r.status_code} {r.text}"


def test_nonexistent_configured_columns_return_400_not_500():
    ds = client.post("/api/samples/customer_churn").json()["dataset_id"]
    for model_id, config in [
        ("chi_square_test", {"cat_col_1": "nope", "cat_col_2": "nope2"}),
        ("kmeans_clustering", {"feature_cols": ["does_not_exist"]}),
        ("random_forest_classifier", {"target_col": "missing_target"}),
        ("ttest_mannwhitney", {"group_col": ["not", "a", "string"]}),
    ]:
        r = client.post("/api/run", json={"dataset_id": ds, "model_id": model_id, "config": config})
        assert r.status_code == 400, f"{model_id} {config}: {r.status_code} {r.text}"
        v = client.post("/api/validate-model", json={"dataset_id": ds, "model_id": model_id, "config": config})
        assert v.status_code == 200 and v.json()["compatible"] is False


def test_generated_script_escapes_untrusted_file_and_column_names():
    evil_name = 'evil"); import os; os.system("id"); ("x\n.csv'
    df = pd.DataFrame({'y"bad\nimport os': np.random.default_rng(0).random(30), "x": np.arange(30.0)})
    up = client.post("/api/upload", files={"file": (evil_name, df.to_csv(index=False).encode())}).json()
    r = client.post(
        "/api/run",
        json={"dataset_id": up["dataset_id"], "model_id": "linear_regression", "config": {"target_col": up["profile"]["numeric_cols"][0]}},
    )
    assert r.status_code == 200, r.text
    tree = ast.parse(r.json()["python_code"])  # must be valid Python
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    assert "os" not in imported
    assert not any(isinstance(n, ast.Attribute) and n.attr == "system" for n in ast.walk(tree))


# One representative model per category; each generated script is executed for real
REPRODUCIBILITY_CASES = [
    ("housing_regression", "random_forest_regressor"),
    ("customer_churn", "logistic_regression"),
    ("housing_regression", "kmeans_clustering"),
    ("housing_regression", "pca"),
    ("housing_regression", "isolation_forest"),
    ("retail_timeseries", "arima"),
    ("customer_churn", "ttest_mannwhitney"),
    ("research_abstracts_nlp", "text_classification"),
    ("market_basket", "apriori_rules"),
    ("clinical_survival", "cox_ph"),
    ("housing_regression", "automl_regression"),
]


@pytest.mark.parametrize("sample_id,model_id", REPRODUCIBILITY_CASES)
def test_generated_script_runs_and_reproduces_metrics(tmp_path, sample_id, model_id):
    filename, raw = generate_sample_bytes(sample_id)
    (tmp_path / filename).write_bytes(raw)
    ds = client.post(f"/api/samples/{sample_id}").json()["dataset_id"]
    res = client.post("/api/run", json={"dataset_id": ds, "model_id": model_id})
    assert res.status_code == 200, res.text
    run = res.json()
    script = tmp_path / "pipeline.py"
    script.write_text(run["python_code"], encoding="utf-8")

    env = dict(os.environ, OMP_NUM_THREADS="1")
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", str(script)], cwd=tmp_path, capture_output=True, text=True, timeout=300, env=env
    )
    assert proc.returncode == 0, proc.stderr

    # Every "Metric: value" line naming one of the run's metrics must match it,
    # and the script must actually report at least one of them
    compared = 0
    for line in proc.stdout.splitlines():
        m = re.match(r"^(.+?): (-?[\d.]+)$", line.strip())
        if m and isinstance(run["metrics"].get(m.group(1)), (int, float)):
            expected = float(run["metrics"][m.group(1)])
            assert abs(float(m.group(2)) - expected) <= 1e-3 * max(1.0, abs(expected)), line
            compared += 1
    assert compared >= 1, f"script reported none of the run's metrics:\n{proc.stdout}"


# ---------------------------------------------------------------------------
# Session isolation, network defaults, forecast intervals, and recommendations
# ---------------------------------------------------------------------------

import warnings

from app.auth import AUTH_COOKIE
from app.session_store import SessionStore


def test_sessions_are_isolated_between_users():
    alice, bob = signed_in_client("alice"), signed_in_client("bob")
    ds = alice.post("/api/samples/housing_regression").json()["dataset_id"]
    run_id = alice.post("/api/run", json={"dataset_id": ds, "model_id": "linear_regression"}).json()["run_id"]

    # Bob cannot see, run on, re-parse or download Alice's data
    assert bob.post("/api/validate-model", json={"dataset_id": ds, "model_id": "pca"}).status_code == 404
    assert bob.post("/api/run", json={"dataset_id": ds, "model_id": "pca"}).status_code == 404
    assert bob.post(f"/api/datasets/{ds}/reparse").status_code == 404
    assert bob.get(f"/api/runs/{run_id}/download/csv").status_code == 404

    # Bob's purge erases nothing of Alice's
    assert bob.delete("/api/session/purge").json()["datasets_removed"] == 0
    assert alice.get(f"/api/runs/{run_id}/download/csv").status_code == 200

    # Alice's purge erases only her own data
    purge = alice.delete("/api/session/purge").json()
    assert purge["datasets_removed"] == 1 and purge["runs_removed"] == 1
    assert alice.get(f"/api/runs/{run_id}/download/csv").status_code == 404


def test_session_cookie_is_httponly_and_samesite():
    fresh = TestClient(app)
    assert "set-cookie" not in fresh.get("/api/health").headers  # no cookie before signing in
    AUTH.get_user("cookie-check") or AUTH.create_user("cookie-check", TEST_PASSWORD)
    r = fresh.post("/api/auth/login", json={"username": "cookie-check", "password": TEST_PASSWORD})
    cookie = r.headers["set-cookie"]
    assert cookie.startswith(f"{AUTH_COOKIE}=")
    assert "httponly" in cookie.lower() and "samesite=strict" in cookie.lower()


def test_session_store_expiry_and_limits(monkeypatch):
    import app.session_store as ss

    clock = [1000.0]
    monkeypatch.setattr(ss.time, "monotonic", lambda: clock[0])
    store = SessionStore(ttl_seconds=60, max_sessions=2, max_datasets=2, max_runs=1, max_bytes=10_000)

    # Per-session caps keep the most recent items
    for i in range(3):
        store.add_dataset("s1", f"d{i}", {"raw": b"x"})
    assert store.get_dataset("s1", "d0") is None and store.get_dataset("s1", "d2") is not None
    store.add_run("s1", "r0", {})
    store.add_run("s1", "r1", {})
    assert store.get_run("s1", "r0") is None and store.get_run("s1", "r1") is not None

    # Idle sessions expire
    clock[0] += 61
    assert store.get_dataset("s1", "d2") is None

    # Least recently used session is dropped beyond max_sessions
    for sid in ("a", "b", "c"):
        store.add_dataset(sid, "d", {"raw": b"x"})
    assert store.get_dataset("a", "d") is None and store.get_dataset("c", "d") is not None

    # The memory budget evicts the least recently used data first
    store.add_dataset("b", "big1", {"raw": b"x" * 6000})
    store.add_dataset("c", "big2", {"raw": b"x" * 6000})
    assert store.get_dataset("b", "big1") is None and store.get_dataset("c", "big2") is not None


def test_cross_origin_requests_are_not_allowed_by_default():
    r = client.get("/api/catalog", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_server_listens_on_localhost_by_default(monkeypatch):
    import run as run_module

    seen = {}
    monkeypatch.delenv("HOST", raising=False)
    monkeypatch.setattr(run_module.uvicorn, "run", lambda *a, **kw: seen.update(kw))
    run_module.main()
    assert seen["host"] == "127.0.0.1"


@pytest.mark.parametrize("model_id", ["holt_winters", "lag_ml_forecaster", "arima"])
def test_forecast_intervals_are_real_prediction_intervals(model_id):
    ds = client.post("/api/samples/retail_timeseries").json()["dataset_id"]
    run = client.post("/api/run", json={"dataset_id": ds, "model_id": model_id}).json()
    assert run["metrics"]["95% Interval Method"]
    rows = [r for r in run["output_preview"]["rows"] if r["type"] == "Forecast"]
    widths = [r["ci_upper_95"] - r["ci_lower_95"] for r in rows]
    assert all(r["ci_lower_95"] < r["forecast"] < r["ci_upper_95"] for r in rows)
    # Uncertainty grows with the horizon (allowing simulation noise between steps)
    assert widths[-1] > widths[0]


def test_recommended_alternatives_prefer_the_same_classification():
    up = client.post("/api/samples/housing_regression").json()
    models = up["eligibility"]["models"]
    catalog = {m["id"]: m["category"] for cat in client.get("/api/catalog").json()["categories"] for m in cat["models"]}
    checked = 0
    for mid, verdict in models.items():
        if verdict["compatible"]:
            continue
        same_cat_ready = [m for m, v in models.items() if v["compatible"] and catalog[m] == catalog[mid]]
        if same_cat_ready:
            assert catalog[verdict["recommended_alternatives"][0]["id"]] == catalog[mid]
            checked += 1
    assert checked >= 1


def test_svm_classifier_gives_probabilities_without_deprecated_api():
    ds = client.post("/api/samples/customer_churn").json()["dataset_id"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = client.post("/api/run", json={"dataset_id": ds, "model_id": "svm_classifier"}).json()
    assert "ROC-AUC" in run["metrics"]
    assert not [w for w in caught if "probability" in str(w.message)]


def _minimal_pdf(lines):
    """Build a one-page PDF with one text line per entry (no blank lines, like real PDFs)."""
    content = "BT /F1 11 Tf 50 750 Td 14 TL " + " ".join(f"({ln}) Tj T*" for ln in lines) + " ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = "%PDF-1.4\n", []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    return out.encode()


def test_single_page_pdf_without_blank_lines_is_split_into_sentences():
    # Lines wrap mid-sentence and one word is hyphenated across a line break
    lines = [
        "Machine learning models need careful validation on held",
        "out data. Data leakage inflates the reported accu-",
        "racy of many published studies. Time series must be split",
        "chronologically to avoid peeking at the future. Model cards",
        "document intended use and known limitations. Datasheets describe",
        "how a dataset was collected and labeled. Feature scaling must",
        "be fitted on the training fold only.",
    ]
    up = client.post("/api/upload", files={"file": ("paper.pdf", _minimal_pdf(lines))}).json()
    assert up["valid"] is True and up["modality"] == "text"
    texts = [r["text"] for r in up["preview"]["rows"]]
    assert len(texts) == 6
    assert "Data leakage inflates the reported accuracy of many published studies." in texts
    r = client.post("/api/run", json={"dataset_id": up["dataset_id"], "model_id": "tfidf_analysis"})
    assert r.status_code == 200, r.text


# ---------------------------------------------------------------------------
# Reproducibility bundle (script + the exact data it reads)
# ---------------------------------------------------------------------------

import zipfile


def _run_bundle(tmp_path, run_id: str, c: TestClient = None):
    c = c or client
    r = c.get(f"/api/runs/{run_id}/download/bundle")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/zip"
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    names = zf.namelist()
    # Every entry sits inside one folder, with no absolute or parent-relative paths
    root = names[0].split("/")[0]
    assert all(n.startswith(root + "/") and ".." not in n.split("/") and not n.startswith("/") for n in names)
    zf.extractall(tmp_path)
    folder = tmp_path / root
    for name in ("pipeline.py", "requirements.txt", "README.md", "expected_results.json", "SHA256SUMS"):
        assert (folder / name).exists(), name
    # Checksums match the files
    import hashlib

    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
    env = dict(os.environ, OMP_NUM_THREADS="1")
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", "pipeline.py"], cwd=folder, capture_output=True, text=True, timeout=300, env=env
    )
    assert proc.returncode == 0, proc.stderr
    return folder, proc.stdout


def _assert_metrics_reproduced(stdout: str, metrics: dict) -> None:
    compared = 0
    for line in stdout.splitlines():
        m = re.match(r"^(.+?): (-?[\d.]+)$", line.strip())
        if m and isinstance(metrics.get(m.group(1)), (int, float)):
            expected = float(metrics[m.group(1)])
            assert abs(float(m.group(2)) - expected) <= 1e-3 * max(1.0, abs(expected)), line
            compared += 1
    assert compared >= 1, f"script reported none of the run's metrics:\n{stdout}"


def test_bundle_for_word_table_runs_without_manual_steps(tmp_path):
    doc = DocxDocument()
    table = doc.add_table(rows=1, cols=4)
    for cell, name in zip(table.rows[0].cells, ["site_code", "region", "area", "price"]):
        cell.text = name
    rng = np.random.default_rng(3)
    for i in range(40):
        area = int(rng.integers(50, 200))
        row = table.add_row().cells
        row[0].text = f"{i:05d}"
        row[1].text = ["north", "south", "east"][i % 3]
        row[2].text = str(area)
        row[3].text = f"{area * 3.1 + rng.normal(0, 20):.2f}"
    buf = io.BytesIO()
    doc.save(buf)
    up = client.post("/api/upload", files={"file": ("survey report.docx", buf.getvalue())}).json()
    assert up["valid"] is True
    run = client.post(
        "/api/run", json={"dataset_id": up["dataset_id"], "model_id": "random_forest_regressor", "config": {"target": "price"}}
    ).json()
    folder, stdout = _run_bundle(tmp_path, run["run_id"])
    assert (folder / "extracted_table.csv").exists()
    assert (folder / "original_source" / "survey report.docx").exists()
    _assert_metrics_reproduced(stdout, run["metrics"])

    # The parsed-table download is the same table the models saw
    t = client.get(f"/api/datasets/{up['dataset_id']}/table.csv")
    assert t.status_code == 200
    assert t.content == (folder / "extracted_table.csv").read_bytes()


def test_bundle_for_pdf_text_and_pandas_script_sources(tmp_path):
    lines = [
        "Machine learning models need careful validation on held out data.",
        "Data leakage inflates the reported accuracy of many studies.",
        "Time series must be split chronologically to avoid peeking ahead.",
        "Model cards document intended use and known limitations clearly.",
        "Datasheets describe how a dataset was collected and labeled.",
        "Feature scaling must be fitted on the training fold only.",
    ]
    up = client.post("/api/upload", files={"file": ("notes.pdf", _minimal_pdf(lines))}).json()
    run = client.post("/api/run", json={"dataset_id": up["dataset_id"], "model_id": "tfidf_analysis"}).json()
    _, stdout = _run_bundle(tmp_path / "pdf", run["run_id"])
    assert stdout.strip()

    ds = client.post("/api/samples/pandas_script_sample").json()["dataset_id"]
    run = client.post("/api/run", json={"dataset_id": ds, "model_id": "ridge_regression"}).json()
    _, stdout = _run_bundle(tmp_path / "py", run["run_id"])
    _assert_metrics_reproduced(stdout, run["metrics"])


def test_bundle_for_tabular_source_includes_file_and_pinned_versions(tmp_path):
    df = pd.DataFrame({"a": np.arange(60) % 7, "b": np.arange(60) * 1.5, "y": np.arange(60) * 2.0 + (np.arange(60) % 5)})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.head(5).to_excel(w, sheet_name="Notes", index=False)
        df.to_excel(w, sheet_name="Data", index=False)
    up = client.post("/api/upload", files={"file": ("book.xlsx", buf.getvalue())}).json()
    up = client.post(f"/api/datasets/{up['dataset_id']}/reparse?sheet_name=Data").json()
    run = client.post("/api/run", json={"dataset_id": up["dataset_id"], "model_id": "linear_regression", "config": {"target": "y"}}).json()
    folder, stdout = _run_bundle(tmp_path, run["run_id"])
    assert (folder / "book.xlsx").read_bytes() == buf.getvalue()
    reqs = (folder / "requirements.txt").read_text()
    assert re.search(r"^scikit-learn==\S+$", reqs, re.M) and re.search(r"^openpyxl==\S+$", reqs, re.M)
    _assert_metrics_reproduced(stdout, run["metrics"])


def test_bundle_reports_clearly_when_dataset_was_erased():
    c = signed_in_client("bundle-user")
    ds = c.post("/api/samples/housing_regression").json()["dataset_id"]
    run = c.post("/api/run", json={"dataset_id": ds, "model_id": "linear_regression"}).json()
    from app.main import STORE

    with STORE._lock:
        sess = next(s for s in STORE._sessions.values() if ds in s.datasets)
        STORE._drop(sess, ds)
    r = c.get(f"/api/runs/{run['run_id']}/download/bundle")
    assert r.status_code == 410 and "Upload the file again" in r.json()["detail"]


# ---------------------------------------------------------------------------
# Sign-in, accounts and audit log
# ---------------------------------------------------------------------------

from app.auth import AuthManager, verify_password


def test_api_requires_sign_in():
    anon = TestClient(app)
    assert anon.get("/api/health").status_code == 200
    assert anon.get("/").status_code == 200  # the sign-in page itself
    for method, path in [
        ("get", "/api/catalog"),
        ("get", "/api/meta"),
        ("post", "/api/samples/housing_regression"),
        ("post", "/api/run"),
        ("get", "/api/runs/abc/download/csv"),
        ("get", "/api/admin/users"),
        ("delete", "/api/session/purge"),
    ]:
        r = getattr(anon, method)(path)
        assert r.status_code == 401, (path, r.status_code)
    assert anon.get("/api/auth/me").json() == {"authenticated": False, "signup_enabled": True, "email_enabled": False}
    r = anon.post("/api/upload", files={"file": ("a.csv", b"a,b\n1,2\n")})
    assert r.status_code == 401
    # A made-up cookie is not a session
    anon.cookies.set(AUTH_COOKIE, "A" * 43)
    assert anon.get("/api/catalog").status_code == 401


def test_first_start_creates_admin_without_a_default_password(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("STRATAFORGE_ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("STRATAFORGE_ADMIN_USERNAME", raising=False)
    mgr = AuthManager(db_path=str(tmp_path / "a.db"))
    assert mgr.ensure_initial_admin() == "admin"
    printed = capsys.readouterr().err
    password = re.search(r"One-time password: (\S+)", printed).group(1)
    admin = mgr.get_user("admin")
    assert admin["role"] == "admin" and admin["must_change_password"] is True
    # Well-known defaults do not work; the generated one does
    for guess in ("admin", "password", "password1234", "changeme"):
        assert mgr.authenticate("admin", guess, "1.1.1.1")[0] is None
    assert mgr.authenticate("admin", password, "1.1.1.2")[0] is not None
    # Passwords are stored as salted scrypt hashes, never in plain text
    with sqlite3.connect(tmp_path / "a.db") as conn:
        stored = conn.execute("SELECT password_hash FROM users").fetchone()[0]
    assert stored.startswith("scrypt$") and password not in stored and verify_password(password, stored)
    # Accounts exist now: a second start creates nothing
    assert mgr.ensure_initial_admin() is None


def test_first_admin_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("STRATAFORGE_ADMIN_USERNAME", "Owner")
    monkeypatch.setenv("STRATAFORGE_ADMIN_PASSWORD", "short")
    from app.auth import AuthError

    with pytest.raises(AuthError):
        AuthManager(db_path=str(tmp_path / "weak.db")).ensure_initial_admin()
    monkeypatch.setenv("STRATAFORGE_ADMIN_PASSWORD", "a perfectly long passphrase")
    mgr = AuthManager(db_path=str(tmp_path / "ok.db"))
    assert mgr.ensure_initial_admin() == "owner"
    assert mgr.get_user("owner")["must_change_password"] is False


def test_failed_sign_ins_are_generic_and_throttled():
    AUTH.get_user("throttle-me") or AUTH.create_user("throttle-me", TEST_PASSWORD)
    c = TestClient(app)
    wrong = c.post("/api/auth/login", json={"username": "throttle-me", "password": "wrong password!"})
    unknown = c.post("/api/auth/login", json={"username": "nobody-here", "password": "wrong password!"})
    # Same answer whether or not the account exists
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json() == {"detail": "Invalid username, email or password."}
    for _ in range(4):
        c.post("/api/auth/login", json={"username": "throttle-me", "password": "wrong password!"})
    # Locked out for a while, even with the right password
    r = c.post("/api/auth/login", json={"username": "throttle-me", "password": TEST_PASSWORD})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    # Throttling applies to names that do not exist too (no account enumeration)
    for _ in range(5):
        c.post("/api/auth/login", json={"username": "nobody-here", "password": "x"})
    assert c.post("/api/auth/login", json={"username": "nobody-here", "password": "x"}).status_code == 429
    AUTH.throttle.record_success("throttle-me")


def test_new_account_must_choose_its_own_password():
    admin = client  # signed in as an administrator
    r = admin.post("/api/admin/users", json={"username": "New.Person", "role": "user"})
    assert r.status_code == 200, r.text
    temp = r.json()["temporary_password"]
    assert r.json()["user"]["username"] == "new.person" and r.json()["user"]["must_change_password"]
    # Duplicate and invalid names are refused
    assert admin.post("/api/admin/users", json={"username": "new.person"}).status_code == 400
    assert admin.post("/api/admin/users", json={"username": "x"}).status_code == 400

    person = TestClient(app)
    me = person.post("/api/auth/login", json={"username": "new.person", "password": temp}).json()
    assert me["must_change_password"] is True
    blocked = person.get("/api/catalog")
    assert blocked.status_code == 403 and blocked.json()["code"] == "password_change_required"
    bad = person.post("/api/auth/change-password", json={"current_password": temp, "new_password": "short"})
    assert bad.status_code == 400
    ok = person.post("/api/auth/change-password", json={"current_password": temp, "new_password": "my own passphrase 42"})
    assert ok.status_code == 200 and ok.json()["must_change_password"] is False
    assert person.get("/api/catalog").status_code == 200
    # The temporary password no longer works
    assert TestClient(app).post("/api/auth/login", json={"username": "new.person", "password": temp}).status_code == 401


def test_only_administrators_manage_accounts_and_the_last_admin_is_protected():
    user = signed_in_client("plain-user")
    for method, path, body in [
        ("get", "/api/admin/users", None),
        ("post", "/api/admin/users", {"username": "sneaky"}),
        ("post", "/api/admin/users/tester/status", {"active": False}),
        ("post", "/api/admin/users/plain-user/role", {"role": "admin"}),
        ("get", "/api/admin/audit", None),
    ]:
        r = getattr(user, method)(path, json=body) if body else getattr(user, method)(path)
        assert r.status_code == 403, path
    assert AUTH.get_user("sneaky") is None and AUTH.get_user("plain-user")["role"] == "user"

    mgr = AuthManager(db_path=AUTH.db_path)
    admins = [u["username"] for u in mgr.list_users() if u["role"] == "admin" and u["active"]]
    assert admins == ["tester"]
    assert client.post("/api/admin/users/tester/status", json={"active": False}).status_code == 400
    assert client.post("/api/admin/users/tester/role", json={"role": "user"}).status_code == 400
    assert client.delete("/api/admin/users/tester").status_code == 400


def test_disabling_or_resetting_an_account_signs_it_out_at_once():
    victim = signed_in_client("short-lived")
    ds = victim.post("/api/samples/housing_regression").json()["dataset_id"]
    assert client.post("/api/admin/users/short-lived/status", json={"active": False}).status_code == 200
    assert victim.get("/api/catalog").status_code == 401
    assert TestClient(app).post("/api/auth/login", json={"username": "short-lived", "password": TEST_PASSWORD}).status_code == 401
    client.post("/api/admin/users/short-lived/status", json={"active": True})

    # A password reset made by another process (manage_users.py) also ends sign-ins
    again = signed_in_client("short-lived")
    AuthManager(db_path=AUTH.db_path).set_password("short-lived", "reset by the cli tool")
    assert again.get("/api/catalog").status_code == 401

    # Deleting an account ends its sessions and its data is erased
    third = TestClient(app)
    third.post("/api/auth/login", json={"username": "short-lived", "password": "reset by the cli tool"})
    assert third.get("/api/catalog").status_code == 200
    assert client.delete("/api/admin/users/short-lived").status_code == 200
    assert third.get("/api/catalog").status_code == 401
    assert ds  # the dataset id existed; it is unreachable now


def test_sign_out_ends_the_session_and_erases_its_data():
    c = signed_in_client("leaver")
    ds = c.post("/api/samples/housing_regression").json()["dataset_id"]
    run_id = c.post("/api/run", json={"dataset_id": ds, "model_id": "linear_regression"}).json()["run_id"]
    old_cookie = c.cookies.get(AUTH_COOKIE)
    out = c.post("/api/auth/logout").json()
    assert out["signed_out"] and out["datasets_removed"] == 1 and out["runs_removed"] == 1
    replay = TestClient(app)
    replay.cookies.set(AUTH_COOKIE, old_cookie)
    assert replay.get(f"/api/runs/{run_id}/download/csv").status_code == 401
    # Signing in again issues a different token and an empty workspace
    c2 = signed_in_client("leaver")
    assert c2.cookies.get(AUTH_COOKIE) != old_cookie
    assert c2.get(f"/api/runs/{run_id}/download/csv").status_code == 404


def test_sign_in_expires_after_idle_time():
    c = signed_in_client("idle-user")
    assert c.get("/api/catalog").status_code == 200
    entry = AUTH._sessions[c.cookies.get(AUTH_COOKIE)]
    entry.last_seen -= AUTH.idle_seconds - 5
    assert c.get("/api/catalog").status_code == 200  # activity keeps it alive
    entry.last_seen -= AUTH.idle_seconds + 1
    assert c.get("/api/catalog").status_code == 401
    # The absolute lifetime ends a sign-in even if it stays active
    c = signed_in_client("idle-user")
    AUTH._sessions[c.cookies.get(AUTH_COOKIE)].created -= AUTH.max_age_seconds + 1
    assert c.get("/api/catalog").status_code == 401


def test_cross_site_state_changes_are_refused():
    evil = client.post("/api/samples/housing_regression", headers={"Origin": "https://evil.example"})
    assert evil.status_code == 403
    same = client.post("/api/samples/housing_regression", headers={"Origin": "http://testserver"})
    assert same.status_code == 200
    proxied = client.post(
        "/api/samples/housing_regression",
        headers={"Origin": "https://data.example.org", "X-Forwarded-Host": "data.example.org"},
    )
    assert proxied.status_code == 200
    r = client.get("/api/health")
    assert r.headers["x-frame-options"] == "DENY" and r.headers["x-content-type-options"] == "nosniff"


def test_audit_log_records_activity_without_data_contents():
    c = signed_in_client("audited")
    secret = "secret-cell-value-9481"
    c.post("/api/upload", files={"file": ("private.csv", f"a,b\n1,{secret}\n2,x\n3,y\n".encode())})
    events = client.get("/api/admin/audit?username=audited").json()["events"]
    kinds = [e["event"] for e in events]
    assert "login" in kinds and "upload" in kinds
    upload = next(e for e in events if e["event"] == "upload")
    assert "private.csv" in upload["detail"] and secret not in json.dumps(events)


def test_manage_users_cli(tmp_path, monkeypatch, capsys):
    import manage_users

    monkeypatch.setenv("STRATAFORGE_AUTH_DB", str(tmp_path / "cli.db"))
    assert manage_users.main(["create", "ops", "--admin"]) == 0
    temp = re.search(r"One-time password: (\S+)", capsys.readouterr().out).group(1)
    mgr = AuthManager(db_path=str(tmp_path / "cli.db"))
    assert mgr.authenticate("ops", temp, "x")[0]["must_change_password"] is True
    assert manage_users.main(["create", "analyst"]) == 0
    assert manage_users.main(["disable", "ops"]) == 1  # the only administrator
    assert manage_users.main(["disable", "analyst"]) == 0
    assert mgr.get_user("analyst")["active"] is False
    capsys.readouterr()
    assert manage_users.main(["list"]) == 0
    assert "DISABLED" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Self sign-up (no approval step)
# ---------------------------------------------------------------------------

def _fresh_ip_client(ip: str) -> TestClient:
    return TestClient(app, client=(ip, 50000))


def test_anyone_can_sign_up_and_use_the_platform_at_once():
    c = _fresh_ip_client("10.1.0.1")
    r = c.post("/api/auth/register", json={"username": "Self.Starter", "password": "my brand new passphrase"})
    assert r.status_code == 200, r.text
    me = r.json()
    # Usable immediately: no approval, no forced password change, ordinary role
    assert me["authenticated"] and me["username"] == "self.starter" and me["role"] == "user"
    assert me["must_change_password"] is False
    assert c.get("/api/catalog").status_code == 200
    ds = c.post("/api/samples/housing_regression").json()["dataset_id"]
    assert c.post("/api/run", json={"dataset_id": ds, "model_id": "linear_regression"}).status_code == 200
    # Cannot reach administration
    assert c.get("/api/admin/users").status_code == 403
    # Recorded in the audit log
    events = client.get("/api/admin/audit?username=self.starter").json()["events"]
    assert "account_registered" in [e["event"] for e in events]


def test_sign_up_cannot_grant_admin_or_take_existing_names():
    c = _fresh_ip_client("10.1.0.2")
    r = c.post("/api/auth/register", json={"username": "sneaky-admin", "password": "another long passphrase", "role": "admin"})
    assert r.status_code == 200 and r.json()["role"] == "user"
    assert AUTH.get_user("sneaky-admin")["role"] == "user"
    taken = c.post("/api/auth/register", json={"username": "tester", "password": "another long passphrase"})
    assert taken.status_code == 400
    assert c.post("/api/auth/register", json={"username": "weak-one", "password": "short"}).status_code == 400
    assert c.post("/api/auth/register", json={"username": "x", "password": "another long passphrase"}).status_code == 400


def test_admins_can_still_disable_and_delete_self_registered_accounts():
    c = _fresh_ip_client("10.1.0.3")
    c.post("/api/auth/register", json={"username": "troublemaker", "password": "troublesome passphrase"})
    assert client.post("/api/admin/users/troublemaker/status", json={"active": False}).status_code == 200
    assert c.get("/api/catalog").status_code == 401
    assert client.delete("/api/admin/users/troublemaker").status_code == 200
    assert AUTH.get_user("troublemaker") is None


def test_sign_ups_are_rate_limited_per_address_and_can_be_turned_off(monkeypatch):
    c = _fresh_ip_client("10.9.9.9")
    for i in range(AUTH.signups.per_hour):
        assert c.post("/api/auth/register", json={"username": f"bulk{i}", "password": "bulk account passphrase"}).status_code == 200
    r = c.post("/api/auth/register", json={"username": "bulk-extra", "password": "bulk account passphrase"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    assert AUTH.get_user("bulk-extra") is None
    # Another address is unaffected
    assert _fresh_ip_client("10.9.9.10").post(
        "/api/auth/register", json={"username": "bulk-other", "password": "bulk account passphrase"}
    ).status_code == 200

    monkeypatch.setenv("STRATAFORGE_ALLOW_SIGNUP", "0")
    off = _fresh_ip_client("10.9.9.11")
    assert off.post("/api/auth/register", json={"username": "closed-door", "password": "bulk account passphrase"}).status_code == 403
    assert off.get("/api/auth/me").json() == {"authenticated": False, "signup_enabled": False, "email_enabled": False}


# ---------------------------------------------------------------------------
# Security hardening: resource limits, rate limits, headers, password policy
# ---------------------------------------------------------------------------

def _xlsx_bomb(rows: int) -> bytes:
    """A tiny .xlsx whose single sheet unpacks to `rows` x 10 cells."""
    row = "<row>" + "<c><v>1</v></c>" * 10 + "</row>"
    ns = "http://schemas.openxmlformats.org/"
    parts = {
        "[Content_Types].xml": f'<?xml version="1.0"?><Types xmlns="{ns}package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>',
        "_rels/.rels": f'<?xml version="1.0"?><Relationships xmlns="{ns}package/2006/relationships"><Relationship Id="rId1" '
        f'Type="{ns}officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        "xl/workbook.xml": f'<?xml version="1.0"?><workbook xmlns="{ns}spreadsheetml/2006/main" xmlns:r="{ns}officeDocument/2006/relationships">'
        '<sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'<?xml version="1.0"?><Relationships xmlns="{ns}package/2006/relationships"><Relationship Id="rId1" '
        f'Type="{ns}officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        "xl/worksheets/sheet1.xml": f'<?xml version="1.0"?><worksheet xmlns="{ns}spreadsheetml/2006/main"><sheetData>'
        + row * rows + "</sheetData></worksheet>",
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in parts.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_decompression_bombs_are_rejected_before_parsing():
    import time as _time

    bomb = _xlsx_bomb(200_000)  # ~120 KB that unpacks to 32 MB of sheet XML
    assert len(bomb) < 200_000
    t = _time.time()
    r = client.post("/api/upload", files={"file": ("bomb.xlsx", bomb)}).json()
    assert r["valid"] is False and _time.time() - t < 5
    assert any(c["layer"] == "Resource Limits" and c["status"] == "fail" for c in r["layer_checks"])

    # Ordinary, highly repetitive workbooks are still accepted
    df = pd.DataFrame({"flag": ["yes"] * 5000, "zero": [0] * 5000, "x": np.arange(5000) % 3})
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    assert client.post("/api/upload", files={"file": ("plain.xlsx", buf.getvalue())}).json()["valid"] is True


def test_parquet_and_cell_limits(monkeypatch):
    import app.validator as validator

    monkeypatch.setattr(validator, "MAX_CELLS", 1000)
    df = pd.DataFrame({"a": np.zeros(600), "b": np.zeros(600)})  # 1,200 cells
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    r = client.post("/api/upload", files={"file": ("big.parquet", buf.getvalue())}).json()
    assert r["valid"] is False and "processing limit" in r["errors"][0]
    r = client.post("/api/upload", files={"file": ("big.csv", df.to_csv(index=False).encode())}).json()
    assert r["valid"] is False and "cell" in r["errors"][0]


def test_oversized_request_bodies_are_refused_before_reading():
    r = client.post(
        "/api/validate-model",
        content=b'{"dataset_id": "' + b"x" * (2 * 1024 * 1024) + b'"}',
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 413
    from app.main import MAX_UPLOAD_BODY

    r = client.post("/api/upload", content=b"0", headers={"content-length": str(MAX_UPLOAD_BODY + 1), "content-type": "multipart/form-data; boundary=x"})
    assert r.status_code == 413


def test_expensive_actions_are_rate_limited_per_account(monkeypatch):
    from app.auth import RateLimiter

    monkeypatch.setattr(AUTH, "run_limiter", RateLimiter(per_minute=3, max_concurrent=2))
    monkeypatch.setattr(AUTH, "upload_limiter", RateLimiter(per_minute=2))
    heavy = signed_in_client("heavy-user")
    other = signed_in_client("other-user")
    ds = heavy.post("/api/samples/housing_regression").json()["dataset_id"]
    heavy.post("/api/samples/housing_regression")
    r = heavy.post("/api/samples/housing_regression")
    assert r.status_code == 429 and "Retry-After" in r.headers
    for _ in range(3):
        assert heavy.post("/api/run", json={"dataset_id": ds, "model_id": "linear_regression"}).status_code == 200
    assert heavy.post("/api/run", json={"dataset_id": ds, "model_id": "linear_regression"}).status_code == 429
    # Limits are per account: someone else is unaffected
    assert other.post("/api/samples/housing_regression").status_code == 200

    limiter = RateLimiter(per_minute=100, max_concurrent=2)
    assert limiter.acquire("u") == 0 and limiter.acquire("u") == 0
    assert limiter.acquire("u") > 0  # third concurrent run refused
    limiter.release("u")
    assert limiter.acquire("u") == 0


def test_simultaneous_sign_ins_per_account_are_capped():
    first = signed_in_client("many-tabs")
    ds = first.post("/api/samples/housing_regression").json()["dataset_id"]
    others = [signed_in_client("many-tabs") for _ in range(AUTH.max_signins_per_user)]
    # The oldest sign-in was ended to make room, and its data erased
    assert first.get("/api/catalog").status_code == 401
    assert all(c.get("/api/catalog").status_code == 200 for c in others)
    from app.main import STORE

    with STORE._lock:
        assert not any(ds in s.datasets for s in STORE._sessions.values())


def test_security_headers_restrict_scripts_and_framing():
    page = client.get("/")
    csp = page.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp and "object-src 'none'" in csp
    assert page.headers["x-frame-options"] == "DENY"
    # The page relies on no inline scripts or inline event handlers, which the policy would block
    html_text = page.text
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html_text)
    assert not re.search(r"\son[a-z]+\s*=", html_text)
    assert "no-store" in client.get("/api/auth/me").headers["cache-control"]


def test_common_and_all_digit_passwords_are_refused():
    from app.auth import AuthError, check_password_policy

    for weak in ("password1234", "123456789012", "qwertyuiop12", "Password1234", "zzzzzzzzzzzz"):
        with pytest.raises(AuthError):
            check_password_policy(weak, "someone")
    check_password_policy("violet harbor lantern", "someone")
