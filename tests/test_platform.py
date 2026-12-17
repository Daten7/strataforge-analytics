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

from app.main import app

client = TestClient(app)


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

from app.session_store import SESSION_COOKIE, SessionStore


def test_sessions_are_isolated_between_browsers():
    alice, bob = TestClient(app), TestClient(app)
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
    r = fresh.get("/api/health")
    cookie = r.headers["set-cookie"]
    assert cookie.startswith(f"{SESSION_COOKIE}=")
    assert "httponly" in cookie.lower() and "samesite=lax" in cookie.lower()
    # An existing valid session is kept, not reissued
    assert "set-cookie" not in fresh.get("/api/health").headers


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
