"""Saved projects, tuning, notebook export and trained-model download."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
import zipfile

import pandas as pd
import pytest

from test_platform import TEST_PASSWORD, signed_in_client  # sets the throwaway storage first

from app.auth import AuthManager
from app.engine import run_model, tunable_params
from app.main import PROJECTS
from app.models_catalog import MODELS, MODELS_BY_ID
from app.projects import ProjectError, ProjectStore
from app.samples import generate_sample_bytes
from app.validator import parse_uploaded_file, profile_and_audit_dataframe


def load_sample(c, sample: str = "customer_churn") -> dict:
    r = c.post(f"/api/samples/{sample}")
    assert r.status_code == 200, r.text
    return r.json()


def run(c, dataset_id: str, model_id: str = "logistic_regression", **extra) -> dict:
    r = c.post("/api/run", json={"dataset_id": dataset_id, "model_id": model_id, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def project(c, name: str = "Churn") -> str:
    r = c.post("/api/projects", json={"name": name})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def save(c, pid: str, run_id: str, note: str = "") -> str:
    r = c.post(f"/api/projects/{pid}/runs", json={"run_id": run_id, "note": note})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def files_of(pid: str) -> list:
    folder = PROJECTS._path(pid)
    return sorted(os.listdir(folder)) if os.path.isdir(folder) else []


# ---------------------------------------------------------------------------
# Saved projects
# ---------------------------------------------------------------------------

def test_saved_run_survives_sign_out_with_every_download():
    c = signed_in_client("keeper")
    done = run(c, load_sample(c)["dataset_id"])
    formats = ("csv", "json", "html", "modelcard", "python", "notebook")
    before = {f: c.get(f"/api/runs/{done['run_id']}/download/{f}").content for f in formats}
    pid = project(c)
    saved = save(c, pid, done["run_id"], "first try")
    c.post("/api/auth/logout")

    c = signed_in_client("keeper")
    assert c.get("/api/runs").json()["runs"] == []
    listed = c.get(f"/api/projects/{pid}").json()["runs"]
    assert [(r["id"], r["note"], r["model_id"], r["has_model"]) for r in listed] == [
        (saved, "first try", "logistic_regression", True)
    ]
    assert listed[0]["metrics"] == done["metrics"]
    assert c.get(f"/api/projects/{pid}/runs/{saved}").json() == done
    url = f"/api/projects/{pid}/runs/{saved}/download"
    for fmt, content in before.items():
        assert c.get(f"{url}/{fmt}").content == content, fmt
    for fmt in ("model", "bundle"):
        r = c.get(f"{url}/{fmt}")
        assert r.status_code == 200 and zipfile.ZipFile(io.BytesIO(r.content)).testzip() is None

    # The data can go straight back into the workbench and gives the same result
    opened = c.post(f"/api/projects/{pid}/datasets/{listed[0]['dataset_id']}/open").json()
    assert run(c, opened["dataset_id"])["metrics"] == done["metrics"]


def test_projects_are_private_to_their_owner():
    c = signed_in_client("owner-a")
    pid = project(c)
    rid = save(c, pid, run(c, load_sample(c)["dataset_id"])["run_id"])
    did = c.get(f"/api/projects/{pid}").json()["runs"][0]["dataset_id"]
    # Administrators have no access either
    other = signed_in_client("owner-b", role="admin")
    base = f"/api/projects/{pid}"
    assert other.get("/api/projects").json()["projects"] == []
    for method, path, body in [
        ("GET", base, None),
        ("POST", base, {"name": "mine now"}),
        ("DELETE", base, None),
        ("POST", f"{base}/runs", {"run_id": run(other, load_sample(other)["dataset_id"])["run_id"]}),
        ("GET", f"{base}/runs/{rid}", None),
        ("DELETE", f"{base}/runs/{rid}", None),
        ("GET", f"{base}/runs/{rid}/download/csv", None),
        ("GET", f"{base}/runs/{rid}/download/model", None),
        ("GET", f"{base}/runs/{rid}/download/bundle", None),
        ("POST", f"{base}/datasets/{did}/open", None),
    ]:
        assert other.request(method, path, json=body).status_code == 404, (method, path)
    # An own project cannot be used to reach someone else's files
    mine = project(other)
    assert other.get(f"/api/projects/{mine}/runs/{rid}").status_code == 404
    assert other.post(f"/api/projects/{mine}/datasets/{did}/open").status_code == 404
    assert c.get(base).json()["name"] == "Churn"


def test_deleting_runs_projects_and_purging():
    c = signed_in_client("tidy")
    ds = load_sample(c)["dataset_id"]
    pid = project(c)
    first, second = run(c, ds), run(c, ds, "gaussian_nb")
    a, b = save(c, pid, first["run_id"]), save(c, pid, second["run_id"])
    assert c.post(f"/api/projects/{pid}/runs", json={"run_id": first["run_id"]}).status_code == 400  # saved already
    assert sum(f.endswith(".data") for f in files_of(pid)) == 1  # both runs share one copy of the file

    c.delete("/api/session/purge")
    assert c.get("/api/runs").json()["runs"] == []
    assert len(c.get(f"/api/projects/{pid}").json()["runs"]) == 2

    assert c.delete(f"/api/projects/{pid}/runs/{a}").status_code == 200
    assert c.get(f"/api/projects/{pid}/runs/{b}/download/bundle").status_code == 200  # data still there
    c.delete(f"/api/projects/{pid}/runs/{b}")
    assert files_of(pid) == []
    assert c.delete(f"/api/projects/{pid}").status_code == 200
    assert not os.path.exists(PROJECTS._path(pid))


def test_projects_follow_a_rename_and_vanish_with_the_account():
    c = signed_in_client("mover")
    pid = project(c)
    save(c, pid, run(c, load_sample(c)["dataset_id"])["run_id"])
    r = c.post("/api/account/username", json={"new_username": "moved", "current_password": TEST_PASSWORD})
    assert r.status_code == 200, r.text
    assert "uid" not in r.json()
    assert [p["id"] for p in c.get("/api/projects").json()["projects"]] == [pid]

    # Someone who takes over the old name does not get the projects
    assert signed_in_client("mover").get("/api/projects").json()["projects"] == []

    assert c.post("/api/account/delete", json={"current_password": TEST_PASSWORD}).status_code == 200
    assert not os.path.exists(PROJECTS._path(pid))

    # Same when an administrator deletes the account
    c = signed_in_client("removed")
    pid = project(c)
    save(c, pid, run(c, load_sample(c)["dataset_id"])["run_id"])
    admin = signed_in_client("tester", role="admin")
    assert all("uid" not in u for u in admin.get("/api/admin/users").json()["users"])
    assert admin.delete("/api/admin/users/removed").status_code == 200
    assert not os.path.exists(PROJECTS._path(pid))
    assert signed_in_client("removed").get("/api/projects").json()["projects"] == []


def _save_args(run_id: str, raw: bytes = b"a,b\n1,2\n") -> dict:
    return dict(
        summary={"run_id": run_id},
        payload={"result": {}},
        output_csv=b"a\n1\n",
        model=None,
        dataset={"data_key": raw[:20].hex(), "filename": "d.csv", "raw": raw, "sheet_name": None, "docx_mode": None},
    )


def test_storage_limits_leave_nothing_behind(tmp_path):
    store = ProjectStore(str(tmp_path / "p"))
    pid = store.create_project("u1", "  Trials\n2026 ")["id"]
    assert store.get_project("u1", pid)["name"] == "Trials 2026"
    with pytest.raises(ProjectError, match="name"):
        store.create_project("u1", "   ")
    store.max_owner_bytes = 5000
    store.save_run("u1", pid, **_save_args("r1"))
    files = sorted(os.listdir(store._path(pid)))
    with pytest.raises(ProjectError, match="project storage"):
        store.save_run("u1", pid, **_save_args("r2", b"x" * 6000))
    store.max_owner_bytes, store.max_total_bytes = 10**9, 5000
    with pytest.raises(ProjectError, match="full"):
        store.save_run("u1", pid, **_save_args("r2", b"x" * 6000))
    assert sorted(os.listdir(store._path(pid))) == files
    assert len(store.get_project("u1", pid)["runs"]) == 1


def test_failed_write_is_rolled_back(tmp_path, monkeypatch):
    store = ProjectStore(str(tmp_path / "p"))
    pid = store.create_project("u1", "P")["id"]
    write = store._write

    def full_disk(project_id, name, data):
        if name.endswith("output.csv.gz"):
            raise OSError("No space left on device")
        write(project_id, name, data)

    monkeypatch.setattr(store, "_write", full_disk)
    with pytest.raises(OSError):
        store.save_run("u1", pid, **_save_args("r1"))
    assert os.listdir(store._path(pid)) == []
    assert store.get_project("u1", pid)["runs"] == []
    assert store.list_projects("u1")["bytes_used"] == 0


def test_accounts_from_older_databases_get_an_id(tmp_path):
    path = str(tmp_path / "auth.db")
    auth = AuthManager(path)
    auth.create_user("veteran", TEST_PASSWORD)
    conn = sqlite3.connect(path)
    with conn:
        conn.execute("ALTER TABLE users DROP COLUMN uid")
    conn.close()
    uid = AuthManager(path).get_user("veteran")["uid"]
    assert uid and AuthManager(path).get_user("veteran")["uid"] == uid


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------

def test_tuning_through_the_api():
    c = signed_in_client("tuner")
    ds = load_sample(c)["dataset_id"]
    done = run(c, ds, "decision_tree_classifier", params={"max_depth": 20, "test_size": 0.3}, tune_trials=6)
    tuning = done["tuning"]
    assert tuning["trials"] == 6 and tuning["best_score"] >= tuning["initial_score"]
    assert done["params_used"] == tuning["best_params"] and done["params_used"]["test_size"] == 0.3
    search = next(t for t in done["tables"] if t["title"].startswith("Hyperparameter Search"))
    assert len(search["rows"]) == 6
    assert any("training rows only" in s for s in done["leakage_audit"]["protections_enforced"])
    # Same data, same seed, same outcome; and the chosen settings alone give the same model
    assert run(c, ds, "decision_tree_classifier", params={"max_depth": 20, "test_size": 0.3}, tune_trials=6)["tuning"] == tuning
    plain = run(c, ds, "decision_tree_classifier", params=done["params_used"])
    assert plain["metrics"] == done["metrics"] and plain["tuning"] is None

    body = {"dataset_id": ds, "model_id": "gaussian_nb", "tune_trials": 5}
    assert "no settings to tune" in c.post("/api/run", json=body).json()["detail"]
    assert c.post("/api/run", json={**body, "tune_trials": 51}).status_code == 422
    tunable = {m["id"] for cat in c.get("/api/catalog").json()["categories"] for m in cat["models"] if m["tunable"]}
    assert "ridge_regression" in tunable and not tunable & {"linear_regression", "gaussian_nb", "kmeans_clustering"}


def test_test_rows_do_not_influence_tuning():
    """Scrambling the held-out targets must leave the search unchanged."""
    from sklearn.model_selection import train_test_split

    filename, raw = generate_sample_bytes("housing_regression")
    df = parse_uploaded_file(filename, raw)["dataframe"]
    result, _ = run_model(df, filename, profile_and_audit_dataframe(df), "ridge_regression", tune_trials=5)
    target = result["config_used"]["target_col"]
    config = {k: result["config_used"][k] for k in ("target_col", "feature_cols")}
    _, held_out = train_test_split(df.index, test_size=0.2, random_state=42)
    changed = df.copy()
    changed.loc[held_out, target] = changed.loc[held_out, target].sample(frac=1, random_state=1).values
    again, _ = run_model(
        changed, filename, profile_and_audit_dataframe(changed), "ridge_regression", config=config, tune_trials=5
    )
    assert again["tuning"] == result["tuning"]
    assert again["metrics"]["Test R²"] != result["metrics"]["Test R²"]


@pytest.mark.parametrize("model_id", [m["id"] for m in MODELS if tunable_params(m)])
def test_every_tunable_model_can_be_tuned(model_id):
    regression = MODELS_BY_ID[model_id]["category"] == "regression"
    filename, raw = generate_sample_bytes("housing_regression" if regression else "customer_churn")
    df = parse_uploaded_file(filename, raw)["dataframe"].head(120)
    result, _ = run_model(df, filename, profile_and_audit_dataframe(df), model_id, tune_trials=2)
    specs = {p["name"]: p for p in tunable_params(MODELS_BY_ID[model_id])}
    assert all(specs[n]["min"] <= result["params_used"][n] <= specs[n]["max"] for n in specs)


# ---------------------------------------------------------------------------
# Notebook and trained model
# ---------------------------------------------------------------------------

def test_notebook_holds_the_whole_script_and_runs(tmp_path):
    c = signed_in_client("notebooks")
    done = run(c, load_sample(c)["dataset_id"], "random_forest_classifier")
    notebook = json.loads(c.get(f"/api/runs/{done['run_id']}/download/notebook").content)
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 5)
    assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])
    cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(cells) > 3
    lines = [ln for cell in cells for ln in cell.splitlines() if ln.strip() and ln != "df.head()"]
    script = done["python_code"].split('"""\n', 1)[1]
    assert lines == [ln for ln in script.splitlines() if ln.strip()]

    # Run cell by cell in one namespace, as Jupyter does, next to the data from the bundle
    zipfile.ZipFile(io.BytesIO(c.get(f"/api/runs/{done['run_id']}/download/bundle").content)).extractall(tmp_path)
    folder = next(tmp_path.iterdir())
    assert (folder / "pipeline.ipynb").exists()
    runner = "import json\nns = {}\nfor c in json.load(open('pipeline.ipynb', encoding='utf-8'))['cells']:\n    if c['cell_type'] == 'code': exec(''.join(c['source']), ns)\n"
    proc = subprocess.run([sys.executable, "-W", "ignore", "-c", runner], cwd=folder, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert f"{done['metrics']['Test Accuracy']:.4f}" in proc.stdout


@pytest.mark.parametrize("sample, model_id", [("customer_churn", "xgboost_classifier"), ("housing_regression", "automl_regression")])
def test_trained_model_scores_new_rows_outside_the_platform(tmp_path, sample, model_id):
    c = signed_in_client("shipper")
    ds = load_sample(c, sample)["dataset_id"]
    done = run(c, ds, model_id)
    r = c.get(f"/api/runs/{done['run_id']}/download/model")
    assert r.status_code == 200
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(tmp_path)
    folder = next(tmp_path.iterdir())
    (tmp_path / "rows.csv").write_bytes(c.get(f"/api/datasets/{ds}/table.csv").content)
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", str(folder / "predict.py"), "rows.csv", "out.csv"],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    target = json.loads((folder / "model_info.json").read_text())["target"]
    mine = pd.read_csv(tmp_path / "out.csv")["predicted_" + target]
    expected = pd.read_csv(io.BytesIO(c.get(f"/api/runs/{done['run_id']}/download/csv").content))
    column = "best_model_prediction" if model_id.startswith("automl") else "predicted_" + target
    if mine.dtype.kind == "f":
        assert (mine - expected[column]).abs().max() < 0.001
    else:
        assert mine.tolist() == expected[column].tolist()


def test_no_trained_model_where_there_is_none(monkeypatch):
    c = signed_in_client("shipper")
    done = run(c, load_sample(c)["dataset_id"], "kmeans_clustering")
    assert done["has_model"] is False
    assert c.get(f"/api/runs/{done['run_id']}/download/model").status_code == 404
    # Oversized models are left out instead of failing the run
    monkeypatch.setattr("app.exports.MAX_MODEL_BYTES", 100)
    done = run(c, load_sample(c)["dataset_id"])
    assert done["has_model"] is False


def test_uploaded_model_files_are_still_refused():
    c = signed_in_client("shipper")
    for name in ("model.joblib", "model.pkl"):
        r = c.post("/api/upload", files={"file": (name, b"\x80\x04\x95fake", "application/octet-stream")})
        assert r.json()["valid"] is False
