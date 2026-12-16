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
                "feature_cols": ["sale_price_usd", "sqft", "bedrooms"],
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
