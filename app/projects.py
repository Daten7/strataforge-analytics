"""Saved projects: datasets and model runs a person chose to keep.

Everything else on the platform lives in memory and is erased at sign-out. A run reaches
this store only when its owner saves it. Each project belongs to one account, identified by
the account's permanent id (usernames can change and be reused).

Layout under STRATAFORGE_PROJECTS_DIR (default <project>/data/projects):
  projects.db              names, notes and run summaries (SQLite)
  files/<project>/...      uploaded files, results, output tables and trained models

Encrypted runs keep their files, note, file name and results encrypted (app/encryption.py).
Project names, dates and sizes are not encrypted.

Limits (environment variables):
  STRATAFORGE_MAX_PROJECT_MB          saved data per account (default 500)
  STRATAFORGE_MAX_ALL_PROJECTS_MB     saved data of all accounts together (default 10240)
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import shutil
import sqlite3
import threading
import uuid
from base64 import b64decode, b64encode
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from app.encryption import Cipher, DecryptionError, KeyUnavailable, load_key

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DIR = os.path.join(BASE_DIR, "data", "projects")
MAX_PROJECTS = 100
MAX_RUNS_PER_PROJECT = 500
MAX_NAME = 80
MAX_NOTE = 500
KEY_PROBLEM = "Encrypted files are unavailable because the server's encryption key is missing or wrong. Ask whoever runs this server."

log = logging.getLogger(__name__)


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
        self._cipher: Optional[Cipher] = None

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
                            encrypted INTEGER NOT NULL DEFAULT 0,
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
                            encrypted INTEGER NOT NULL DEFAULT 0,
                            UNIQUE (project_id, source_run_id)
                        );
                        CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);
                        """
                    )
                    for table in ("datasets", "runs"):  # databases from before encryption
                        if "encrypted" not in {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}:
                            conn.execute(f"ALTER TABLE {table} ADD COLUMN encrypted INTEGER NOT NULL DEFAULT 0")
                    conn.commit()
                    self._ready = True
                with conn:
                    yield conn
            finally:
                conn.close()

    def _path(self, project_id: str, name: str = "") -> str:
        # Ids are generated here and looked up in the database first, never taken from a request
        return os.path.join(self.folder, "files", project_id, name)

    # -- encryption -----------------------------------------------------------

    def _get_cipher(self, conn: sqlite3.Connection, create: bool = False) -> Cipher:
        """The cipher for this store. A key is only created before the first encrypted run, so a
        lost key is reported instead of being silently replaced by a new one."""
        if self._cipher is None:
            row = conn.execute("SELECT value FROM settings WHERE name = 'key_id'").fetchone()
            try:
                cipher = Cipher(load_key(create=create and row is None))
            except KeyUnavailable as exc:
                log.error("Encrypted projects are unavailable: %s", exc)
                raise ProjectError(KEY_PROBLEM) from None
            if row is None:
                if not create:
                    raise ProjectError(KEY_PROBLEM)
                conn.execute("INSERT INTO settings VALUES ('key_id', ?)", (cipher.key_id,))
                return cipher  # remembered next time, once this is committed
            if row["value"] != cipher.key_id:
                log.error("Encrypted projects are unavailable: this is not the key they were encrypted with")
                raise ProjectError(KEY_PROBLEM)
            self._cipher = cipher
        return self._cipher

    def _open(self, conn: sqlite3.Connection, row: sqlite3.Row, data: bytes, context: str) -> bytes:
        if not row["encrypted"]:
            return data
        try:
            return self._get_cipher(conn).decrypt(data, context)
        except DecryptionError:
            raise ProjectError("This saved run is damaged and cannot be opened.") from None

    def _open_text(self, conn: sqlite3.Connection, row: sqlite3.Row, column: str) -> str:
        text = row[column]
        if not row["encrypted"] or not text:
            return text
        return self._open(conn, row, b64decode(text), f"{row['id']}/{column}").decode("utf-8")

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
            project["runs"] = [self._list_entry(conn, r) for r in rows]
        return project

    def _list_entry(self, conn: sqlite3.Connection, row: sqlite3.Row) -> Dict[str, Any]:
        entry = {"id": row["id"], "saved_at": row["saved_at"], "dataset_id": row["dataset_id"], "encrypted": bool(row["encrypted"])}
        try:
            return {**json.loads(self._open_text(conn, row, "summary")), **entry, "note": self._open_text(conn, row, "note")}
        except ProjectError as exc:  # still listed, so it can be seen and deleted
            return {**entry, "locked": str(exc), "run_id": row["source_run_id"], "completed_at": row["saved_at"], "note": ""}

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
        encrypt: bool = False,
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
                cipher = self._get_cipher(conn, create=True) if encrypt else None

                def seal(data: bytes, context: str) -> bytes:
                    return cipher.encrypt(data, context) if cipher else data

                def seal_text(text: str, context: str) -> str:
                    return b64encode(seal(text.encode("utf-8"), context)).decode("ascii") if cipher and text else text

                # Encrypted and unencrypted runs never share a data file. The plain key is a hash of
                # the file, which would let anyone holding a copy recognise it
                data_key = f"sealed:{cipher.fingerprint(dataset['data_key'].encode())}" if cipher else dataset["data_key"]
                known = conn.execute(
                    "SELECT id FROM datasets WHERE project_id = ? AND data_key = ?", (project_id, data_key)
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
                    self._write(project_id, written[-1], seal(dataset["raw"], written[-1]))
                    conn.execute(
                        "INSERT INTO datasets (id, project_id, data_key, filename, sheet_name, docx_mode, bytes, encrypted)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            dataset_id,
                            project_id,
                            data_key,
                            seal_text(dataset["filename"], f"{dataset_id}/filename"),
                            seal_text(dataset["sheet_name"], f"{dataset_id}/sheet_name"),
                            dataset["docx_mode"],
                            len(dataset["raw"]),
                            int(encrypt),
                        ),
                    )
                for name, data in files.items():
                    written.append(f"{run_id}.{name}")
                    self._write(project_id, written[-1], seal(data, written[-1]))
                now = _now()
                conn.execute(
                    "INSERT INTO runs (id, project_id, dataset_id, source_run_id, summary, note, saved_at, bytes, encrypted)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        project_id,
                        dataset_id,
                        summary["run_id"],
                        seal_text(json.dumps({**summary, "has_model": model is not None}, default=str), f"{run_id}/summary"),
                        seal_text(_clean(note, MAX_NOTE), f"{run_id}/note"),
                        now,
                        run_bytes,
                        int(encrypt),
                    ),
                )
                conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
        except BaseException:
            self._remove(project_id, *written)
            raise
        return run_id

    def _read_run_file(self, conn: sqlite3.Connection, row: sqlite3.Row, suffix: str) -> bytes:
        name = f"{row['id']}.{suffix}"
        return self._open(conn, row, self._read(row["project_id"], name), name)

    def load_run(self, owner: str, project_id: str, run_id: str) -> Dict[str, Any]:
        """The saved payload, plus the id of the dataset it used."""
        with self._db() as conn:
            row = self._require_run(conn, owner, project_id, run_id)
            payload = json.loads(gzip.decompress(self._read_run_file(conn, row, "result.json.gz")))
        return {**payload, "saved_dataset_id": row["dataset_id"]}

    def load_output_csv(self, owner: str, project_id: str, run_id: str) -> bytes:
        with self._db() as conn:
            row = self._require_run(conn, owner, project_id, run_id)
            return gzip.decompress(self._read_run_file(conn, row, "output.csv.gz"))

    def load_model(self, owner: str, project_id: str, run_id: str) -> Optional[bytes]:
        with self._db() as conn:
            row = self._require_run(conn, owner, project_id, run_id)
            has_model = json.loads(self._open_text(conn, row, "summary")).get("has_model")
            return self._read_run_file(conn, row, "model.joblib") if has_model else None

    def load_dataset(self, owner: str, project_id: str, dataset_id: str) -> Dict[str, Any]:
        with self._db() as conn:
            self._require(conn, owner, project_id)
            row = conn.execute(
                "SELECT * FROM datasets WHERE id = ? AND project_id = ?", (dataset_id, project_id)
            ).fetchone()
            if row is None:
                raise ProjectNotFound("Saved dataset not found.")
            name = f"{dataset_id}.data"
            return {
                "filename": self._open_text(conn, row, "filename"),
                "sheet_name": self._open_text(conn, row, "sheet_name"),
                "docx_mode": row["docx_mode"],
                "raw": self._open(conn, row, self._read(project_id, name), name),
            }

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
