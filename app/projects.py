"""Saved projects: datasets and model runs a person chose to keep.

Everything else on the platform lives in memory and is erased at sign-out. A run reaches
this store only when its owner saves it. Each project belongs to one account, identified by
the account's permanent id (usernames can change and be reused).

Layout under STRATAFORGE_PROJECTS_DIR (default <project>/data/projects):
  projects.db              names, notes and run summaries (SQLite)
  files/<project>/...      uploaded files, results, output tables and trained models

Limits (environment variables):
  STRATAFORGE_MAX_PROJECT_MB          saved data per account (default 500)
  STRATAFORGE_MAX_ALL_PROJECTS_MB     saved data of all accounts together (default 10240)
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DIR = os.path.join(BASE_DIR, "data", "projects")
MAX_PROJECTS = 100
MAX_RUNS_PER_PROJECT = 500
MAX_NAME = 80
MAX_NOTE = 500


class ProjectError(ValueError):
    """A request that breaks a rule; the message is safe to show to the user."""


class ProjectNotFound(ProjectError):
    pass


def _env_mb(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except ValueError:
        value = default
    return (value if value > 0 else default) * 1024 * 1024


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _clean(text: Any, limit: int) -> str:
    return "".join(ch if ch.isprintable() else " " for ch in str(text or "")).strip()[:limit]


class ProjectStore:
    def __init__(self, folder: Optional[str] = None) -> None:
        self.folder = folder or os.environ.get("STRATAFORGE_PROJECTS_DIR") or DEFAULT_DIR
        self.max_owner_bytes = _env_mb("STRATAFORGE_MAX_PROJECT_MB", 500)
        self.max_total_bytes = _env_mb("STRATAFORGE_MAX_ALL_PROJECTS_MB", 10240)
        self._lock = threading.RLock()
        self._ready = False

    # -- storage --------------------------------------------------------------

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if not self._ready:
                os.makedirs(os.path.join(self.folder, "files"), mode=0o700, exist_ok=True)
            conn = sqlite3.connect(os.path.join(self.folder, "projects.db"), timeout=10)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                if not self._ready:
                    conn.executescript(
                        """
                        CREATE TABLE IF NOT EXISTS projects (
                            id TEXT PRIMARY KEY,
                            owner TEXT NOT NULL,
                            name TEXT NOT NULL,
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL
                        );
                        CREATE INDEX IF NOT EXISTS projects_owner ON projects (owner);
                        CREATE TABLE IF NOT EXISTS datasets (
                            id TEXT PRIMARY KEY,
                            project_id TEXT NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
                            data_key TEXT NOT NULL,
                            filename TEXT NOT NULL,
                            sheet_name TEXT,
                            docx_mode TEXT,
                            bytes INTEGER NOT NULL,
                            UNIQUE (project_id, data_key)
                        );
                        CREATE TABLE IF NOT EXISTS runs (
                            id TEXT PRIMARY KEY,
                            project_id TEXT NOT NULL REFERENCES projects (id) ON DELETE CASCADE,
                            dataset_id TEXT NOT NULL REFERENCES datasets (id),
                            source_run_id TEXT NOT NULL,
                            summary TEXT NOT NULL,
                            note TEXT NOT NULL DEFAULT '',
                            saved_at TEXT NOT NULL,
                            bytes INTEGER NOT NULL,
                            UNIQUE (project_id, source_run_id)
                        );
                        """
                    )
                    self._ready = True
                with conn:
                    yield conn
            finally:
                conn.close()

    def _path(self, project_id: str, name: str = "") -> str:
        # Ids are generated here and looked up in the database first, never taken from a request
        return os.path.join(self.folder, "files", project_id, name)

    def _write(self, project_id: str, name: str, data: bytes) -> None:
        os.makedirs(self._path(project_id), mode=0o700, exist_ok=True)
        with open(self._path(project_id, name), "wb") as fh:
            fh.write(data)

    def _read(self, project_id: str, name: str) -> bytes:
        try:
            with open(self._path(project_id, name), "rb") as fh:
                return fh.read()
        except FileNotFoundError:
            raise ProjectNotFound("A file of this saved run is missing on the server.") from None

    def _remove(self, project_id: str, *names: str) -> None:
        for name in names:
            try:
                os.remove(self._path(project_id, name))
            except FileNotFoundError:
                pass

    @staticmethod
    def _require(conn: sqlite3.Connection, owner: str, project_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM projects WHERE id = ? AND owner = ?", (project_id, owner)).fetchone()
        if row is None:
            raise ProjectNotFound("Project not found.")
        return row

    def _require_run(self, conn: sqlite3.Connection, owner: str, project_id: str, run_id: str) -> sqlite3.Row:
        self._require(conn, owner, project_id)
        row = conn.execute("SELECT * FROM runs WHERE id = ? AND project_id = ?", (run_id, project_id)).fetchone()
        if row is None:
            raise ProjectNotFound("Saved run not found.")
        return row

    @staticmethod
    def _bytes_used(conn: sqlite3.Connection, owner: Optional[str] = None) -> int:
        where, args = ("WHERE p.owner = ?", (owner,)) if owner else ("", ())
        return sum(
            conn.execute(
                f"SELECT COALESCE(SUM(t.bytes), 0) FROM {table} t JOIN projects p ON p.id = t.project_id {where}", args
            ).fetchone()[0]
            for table in ("datasets", "runs")
        )

    # -- projects -------------------------------------------------------------

    @staticmethod
    def _name(name: Any) -> str:
        clean = _clean(name, MAX_NAME)
        if not clean:
            raise ProjectError("Give the project a name.")
        return clean

    def list_projects(self, owner: str) -> Dict[str, Any]:
        with self._db() as conn:
            rows = conn.execute(
                "SELECT p.id, p.name, p.created_at, p.updated_at,"
                " (SELECT COUNT(*) FROM runs r WHERE r.project_id = p.id) AS runs"
                " FROM projects p WHERE p.owner = ? ORDER BY p.updated_at DESC, p.name",
                (owner,),
            ).fetchall()
            used = self._bytes_used(conn, owner)
        return {"projects": [dict(r) for r in rows], "bytes_used": used, "bytes_allowed": self.max_owner_bytes}

    def create_project(self, owner: str, name: Any) -> Dict[str, Any]:
        clean, pid, now = self._name(name), uuid.uuid4().hex, _now()
        with self._db() as conn:
            if conn.execute("SELECT COUNT(*) FROM projects WHERE owner = ?", (owner,)).fetchone()[0] >= MAX_PROJECTS:
                raise ProjectError(f"You can have at most {MAX_PROJECTS} projects. Delete one first.")
            conn.execute("INSERT INTO projects VALUES (?, ?, ?, ?, ?)", (pid, owner, clean, now, now))
        return {"id": pid, "name": clean, "created_at": now, "updated_at": now, "runs": 0}

    def rename_project(self, owner: str, project_id: str, name: Any) -> str:
        clean = self._name(name)
        with self._db() as conn:
            self._require(conn, owner, project_id)
            conn.execute("UPDATE projects SET name = ? WHERE id = ?", (clean, project_id))
        return clean

    def get_project(self, owner: str, project_id: str) -> Dict[str, Any]:
        with self._db() as conn:
            project = dict(self._require(conn, owner, project_id))
            rows = conn.execute(
                "SELECT * FROM runs WHERE project_id = ? ORDER BY saved_at DESC, rowid DESC", (project_id,)
            ).fetchall()
        project.pop("owner")
        project["runs"] = [
            {**json.loads(r["summary"]), "id": r["id"], "note": r["note"], "saved_at": r["saved_at"], "dataset_id": r["dataset_id"]}
            for r in rows
        ]
        return project

    def delete_project(self, owner: str, project_id: str) -> None:
        with self._db() as conn:
            self._require(conn, owner, project_id)
            conn.execute("DELETE FROM runs WHERE project_id = ?", (project_id,))
            conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            shutil.rmtree(self._path(project_id), ignore_errors=True)

    def delete_owner(self, owner: str) -> int:
        """Erase every project of an account (called when the account is deleted)."""
        ids = [p["id"] for p in self.list_projects(owner)["projects"]]
        for pid in ids:
            self.delete_project(owner, pid)
        return len(ids)

    # -- runs -----------------------------------------------------------------

    def save_run(
        self,
        owner: str,
        project_id: str,
        *,
        summary: Dict[str, Any],
        payload: Dict[str, Any],
        output_csv: bytes,
        model: Optional[bytes],
        dataset: Dict[str, Any],
        note: Any = "",
    ) -> str:
        """Keep a run with the dataset it used. ``dataset`` has data_key, filename, raw, sheet_name, docx_mode."""
        files = {
            "result.json.gz": gzip.compress(json.dumps(payload, default=str).encode("utf-8"), 6),
            "output.csv.gz": gzip.compress(output_csv, 6),
        }
        if model is not None:
            files["model.joblib"] = model
        run_id, written = uuid.uuid4().hex, []
        try:
            with self._db() as conn:
                self._require(conn, owner, project_id)
                if conn.execute(
                    "SELECT 1 FROM runs WHERE project_id = ? AND source_run_id = ?", (project_id, summary["run_id"])
                ).fetchone():
                    raise ProjectError("This run is already saved in that project.")
                count = conn.execute("SELECT COUNT(*) FROM runs WHERE project_id = ?", (project_id,)).fetchone()[0]
                if count >= MAX_RUNS_PER_PROJECT:
                    raise ProjectError(f"A project can hold at most {MAX_RUNS_PER_PROJECT} runs. Delete some or start a new one.")
                known = conn.execute(
                    "SELECT id FROM datasets WHERE project_id = ? AND data_key = ?", (project_id, dataset["data_key"])
                ).fetchone()
                run_bytes = sum(map(len, files.values()))
                needed = run_bytes + (0 if known else len(dataset["raw"]))
                if self._bytes_used(conn, owner) + needed > self.max_owner_bytes:
                    raise ProjectError(
                        f"Saving this would exceed your {self.max_owner_bytes // (1024 * 1024)} MB of project storage. "
                        "Delete runs or projects you no longer need."
                    )
                if self._bytes_used(conn) + needed > self.max_total_bytes:
                    raise ProjectError("The server's project storage is full. Ask an administrator.")
                dataset_id = known["id"] if known else uuid.uuid4().hex
                if not known:
                    written.append(f"{dataset_id}.data")
                    self._write(project_id, written[-1], dataset["raw"])
                    conn.execute(
                        "INSERT INTO datasets VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            dataset_id,
                            project_id,
                            dataset["data_key"],
                            dataset["filename"],
                            dataset["sheet_name"],
                            dataset["docx_mode"],
                            len(dataset["raw"]),
                        ),
                    )
                for name, data in files.items():
                    written.append(f"{run_id}.{name}")
                    self._write(project_id, written[-1], data)
                now = _now()
                conn.execute(
                    "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        project_id,
                        dataset_id,
                        summary["run_id"],
                        json.dumps({**summary, "has_model": model is not None}, default=str),
                        _clean(note, MAX_NOTE),
                        now,
                        run_bytes,
                    ),
                )
                conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
        except BaseException:
            self._remove(project_id, *written)
            raise
        return run_id

    def load_run(self, owner: str, project_id: str, run_id: str) -> Dict[str, Any]:
        """The saved payload, plus the id of the dataset it used."""
        with self._db() as conn:
            row = self._require_run(conn, owner, project_id, run_id)
            payload = json.loads(gzip.decompress(self._read(project_id, f"{run_id}.result.json.gz")))
        return {**payload, "saved_dataset_id": row["dataset_id"]}

    def load_output_csv(self, owner: str, project_id: str, run_id: str) -> bytes:
        with self._db() as conn:
            self._require_run(conn, owner, project_id, run_id)
            return gzip.decompress(self._read(project_id, f"{run_id}.output.csv.gz"))

    def load_model(self, owner: str, project_id: str, run_id: str) -> Optional[bytes]:
        with self._db() as conn:
            row = self._require_run(conn, owner, project_id, run_id)
            has_model = json.loads(row["summary"]).get("has_model")
            return self._read(project_id, f"{run_id}.model.joblib") if has_model else None

    def load_dataset(self, owner: str, project_id: str, dataset_id: str) -> Dict[str, Any]:
        with self._db() as conn:
            self._require(conn, owner, project_id)
            row = conn.execute(
                "SELECT * FROM datasets WHERE id = ? AND project_id = ?", (dataset_id, project_id)
            ).fetchone()
            if row is None:
                raise ProjectNotFound("Saved dataset not found.")
            return {**dict(row), "raw": self._read(project_id, f"{dataset_id}.data")}

    def delete_run(self, owner: str, project_id: str, run_id: str) -> None:
        """Delete a run, and its dataset if no other run in the project uses it."""
        with self._db() as conn:
            dataset_id = self._require_run(conn, owner, project_id, run_id)["dataset_id"]
            conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
            names = [f"{run_id}.{n}" for n in ("result.json.gz", "output.csv.gz", "model.joblib")]
            if not conn.execute("SELECT 1 FROM runs WHERE dataset_id = ?", (dataset_id,)).fetchone():
                conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
                names.append(f"{dataset_id}.data")
            self._remove(project_id, *names)
