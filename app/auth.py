"""Accounts, sign-in sessions, login throttling and the audit log.

Design (modelled on how comparable self-hosted platforms handle it, see README):
  * No public sign-up. An administrator creates every account, like MLflow's
    admin-managed users or Label Studio's invite-only mode.
  * No default password is ever shipped. The first administrator comes from
    STRATAFORGE_ADMIN_USERNAME / STRATAFORGE_ADMIN_PASSWORD, or a random one-time
    password is generated, printed once, and must be changed at first sign-in.
  * Passwords are stored as salted scrypt hashes (stdlib, no extra dependency)
    using one of the OWASP-equivalent scrypt cost settings.
  * Sign-in failures are throttled per username and per client address, with the
    same generic message whether or not the account exists.
  * Sign-in sessions are random tokens held server-side (HttpOnly cookie) with an
    idle timeout and an absolute lifetime; the token is rotated on password change.
  * Security-relevant events (sign-ins, uploads, model runs, account changes) are
    written to an audit log administrators can review. Data contents are never logged.

Settings (environment variables):
  STRATAFORGE_AUTH_DB                path of the SQLite accounts database
                                     (default: <project>/data/strataforge_auth.db)
  STRATAFORGE_ADMIN_USERNAME         first administrator's username (default "admin")
  STRATAFORGE_ADMIN_PASSWORD         first administrator's password (used only when
                                     no account exists yet)
  STRATAFORGE_SESSION_TTL_MINUTES    idle minutes before a sign-in expires (default 120)
  STRATAFORGE_SESSION_MAX_HOURS      absolute sign-in lifetime in hours (default 12)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "strataforge_auth.db")

AUTH_COOKIE = "sf_session"
ROLES = ("admin", "user")
USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,31}$")
MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 256
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{32,64}$")

# scrypt cost: N=2^14, r=8, p=5 is one of the OWASP-equivalent settings (same work
# as N=2^17, p=1) but needs only ~16 MiB per hash, so concurrent sign-ins stay cheap.
SCRYPT_N = 2 ** 14
SCRYPT_R = 8
SCRYPT_P = 5
_SCRYPT_MAXMEM = 64 * 1024 * 1024

# Throttling: after this many failures inside the window an account name is
# delayed (30 s, doubling up to 15 min); an address is blocked after more.
FAILURE_WINDOW_SECONDS = 15 * 60
USERNAME_FREE_FAILURES = 5
USERNAME_MAX_DELAY_SECONDS = 15 * 60
ADDRESS_MAX_FAILURES = 30

AUDIT_MAX_ROWS = 50_000

GENERIC_LOGIN_ERROR = "Invalid username or password."


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
        return value if value > 0 else default
    except ValueError:
        return default


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class AuthError(ValueError):
    """A request that breaks an account rule; the message is safe to show to the user."""


# ---------------------------------------------------------------------------
# Password hashing
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, maxmem=_SCRYPT_MAXMEM, dklen=32
    )
    b64 = lambda b: base64.b64encode(b).decode("ascii")  # noqa: E731
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${b64(salt)}${b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(digest_b64)
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=base64.b64decode(salt_b64),
            n=int(n),
            r=int(r),
            p=int(p),
            maxmem=_SCRYPT_MAXMEM,
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def check_password_policy(password: str, username: str = "") -> None:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"Passwords must be at least {MIN_PASSWORD_LENGTH} characters long.")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise AuthError(f"Passwords can be at most {MAX_PASSWORD_LENGTH} characters long.")
    if username and password.strip().lower() == username.strip().lower():
        raise AuthError("The password must not be the same as the username.")
    if len(set(password)) < 4:
        raise AuthError("The password is too repetitive; use a longer passphrase.")


def normalize_username(username: Any) -> str:
    return str(username or "").strip().lower()


def check_username(username: str) -> str:
    name = normalize_username(username)
    if not USERNAME_RE.match(name):
        raise AuthError(
            "Usernames are 3-32 characters: lowercase letters, digits, '.', '_' or '-', starting with a letter or digit."
        )
    return name


def generate_password() -> str:
    """A random password that meets the policy (about 128 bits)."""
    return secrets.token_urlsafe(16)


# ---------------------------------------------------------------------------
# Login throttling
# ---------------------------------------------------------------------------

class LoginThrottle:
    """Counts recent sign-in failures per account name and per client address."""

    def __init__(self, max_keys: int = 10_000) -> None:
        self._by_user: "OrderedDict[str, Deque[float]]" = OrderedDict()
        self._by_addr: "OrderedDict[str, Deque[float]]" = OrderedDict()
        self._max_keys = max_keys
        self._lock = threading.Lock()

    @staticmethod
    def _recent(table: "OrderedDict[str, Deque[float]]", key: str, now: float) -> Deque[float]:
        q = table.get(key)
        if q is None:
            return deque()
        while q and q[0] < now - FAILURE_WINDOW_SECONDS:
            q.popleft()
        if not q:
            table.pop(key, None)
        return q

    def retry_after(self, username: str, address: str) -> int:
        """Seconds the caller must wait before another attempt (0 = allowed now)."""
        now = time.monotonic()
        with self._lock:
            wait = 0.0
            user_q = self._recent(self._by_user, username, now)
            excess = len(user_q) - USERNAME_FREE_FAILURES
            if excess >= 0:
                delay = min(30 * (2 ** excess), USERNAME_MAX_DELAY_SECONDS)
                wait = max(wait, user_q[-1] + delay - now)
            addr_q = self._recent(self._by_addr, address, now)
            if len(addr_q) >= ADDRESS_MAX_FAILURES:
                wait = max(wait, addr_q[0] + FAILURE_WINDOW_SECONDS - now)
            return int(wait + 0.999) if wait > 0 else 0

    def record_failure(self, username: str, address: str) -> None:
        now = time.monotonic()
        with self._lock:
            for table, key in ((self._by_user, username), (self._by_addr, address)):
                q = table.setdefault(key, deque())
                q.append(now)
                table.move_to_end(key)
                while len(table) > self._max_keys:
                    table.popitem(last=False)

    def record_success(self, username: str) -> None:
        with self._lock:
            self._by_user.pop(username, None)


# ---------------------------------------------------------------------------
# Accounts, sessions and audit log
# ---------------------------------------------------------------------------

@dataclass
class _SignIn:
    username: str
    workspace_id: str  # key of the user's in-memory datasets and runs
    epoch: int  # account's auth_epoch when signed in
    created: float
    last_seen: float


class AuthManager:
    def __init__(
        self,
        db_path: Optional[str] = None,
        idle_seconds: Optional[float] = None,
        max_age_seconds: Optional[float] = None,
    ) -> None:
        self.db_path = db_path or os.environ.get("STRATAFORGE_AUTH_DB") or DEFAULT_DB_PATH
        self.idle_seconds = idle_seconds or _env_int("STRATAFORGE_SESSION_TTL_MINUTES", 120) * 60
        self.max_age_seconds = max_age_seconds or _env_int("STRATAFORGE_SESSION_MAX_HOURS", 12) * 3600
        self.throttle = LoginThrottle()
        self._sessions: Dict[str, _SignIn] = {}
        self._lock = threading.RLock()
        self._db_ready = False
        self._dummy_hash: Optional[str] = None

    # -- database -------------------------------------------------------------

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        if not self._db_ready:
            self._init_db()
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock:
            if self._db_ready:
                return
            folder = os.path.dirname(os.path.abspath(self.db_path))
            os.makedirs(folder, mode=0o700, exist_ok=True)
            fresh = not os.path.exists(self.db_path)
            conn = sqlite3.connect(self.db_path, timeout=10)
            try:
                with conn:
                    conn.executescript(
                        """
                        CREATE TABLE IF NOT EXISTS users (
                            username TEXT PRIMARY KEY,
                            password_hash TEXT NOT NULL,
                            role TEXT NOT NULL CHECK (role IN ('admin', 'user')),
                            active INTEGER NOT NULL DEFAULT 1,
                            must_change_password INTEGER NOT NULL DEFAULT 0,
                            created_at TEXT NOT NULL,
                            created_by TEXT,
                            last_login_at TEXT,
                            -- bumped on password change: older sign-ins stop working,
                            -- even ones held by another process
                            auth_epoch INTEGER NOT NULL DEFAULT 0
                        );
                        CREATE TABLE IF NOT EXISTS audit_log (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            at TEXT NOT NULL,
                            username TEXT,
                            address TEXT,
                            event TEXT NOT NULL,
                            detail TEXT
                        );
                        """
                    )
            finally:
                conn.close()
            if fresh:
                try:
                    os.chmod(self.db_path, 0o600)
                except OSError:
                    pass
            self._db_ready = True

    # -- users ----------------------------------------------------------------

    @staticmethod
    def _public(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "username": row["username"],
            "role": row["role"],
            "active": bool(row["active"]),
            "must_change_password": bool(row["must_change_password"]),
            "created_at": row["created_at"],
            "created_by": row["created_by"],
            "last_login_at": row["last_login_at"],
            "auth_epoch": row["auth_epoch"],
        }

    def user_count(self) -> int:
        with self._db() as conn:
            return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def get_user(self, username: str) -> Optional[Dict[str, Any]]:
        with self._db() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (normalize_username(username),)).fetchone()
        return self._public(row) if row else None

    def list_users(self) -> List[Dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY username").fetchall()
        return [self._public(r) for r in rows]

    def create_user(
        self,
        username: str,
        password: str,
        role: str = "user",
        must_change_password: bool = False,
        created_by: Optional[str] = None,
    ) -> Dict[str, Any]:
        name = check_username(username)
        if role not in ROLES:
            raise AuthError(f"Role must be one of: {', '.join(ROLES)}.")
        check_password_policy(password, name)
        pw_hash = hash_password(password)
        try:
            with self._db() as conn:
                conn.execute(
                    "INSERT INTO users (username, password_hash, role, active, must_change_password, created_at, created_by)"
                    " VALUES (?, ?, ?, 1, ?, ?, ?)",
                    (name, pw_hash, role, int(must_change_password), _now_iso(), created_by),
                )
        except sqlite3.IntegrityError:
            raise AuthError(f"An account named '{name}' already exists.")
        return self.get_user(name)  # type: ignore[return-value]

    def _require(self, conn: sqlite3.Connection, username: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (normalize_username(username),)).fetchone()
        if row is None:
            raise AuthError("No such account.")
        return row

    def _active_admins_other_than(self, conn: sqlite3.Connection, username: str) -> int:
        return conn.execute(
            "SELECT COUNT(*) FROM users WHERE role = 'admin' AND active = 1 AND username != ?", (username,)
        ).fetchone()[0]

    def set_password(
        self, username: str, password: str, must_change_password: bool = False, keep_token: Optional[str] = None
    ) -> List[str]:
        """Set a new password and sign the account out everywhere (except ``keep_token``).

        Returns the workspace ids of the ended sessions, whose data should be erased.
        """
        with self._db() as conn:
            row = self._require(conn, username)
            check_password_policy(password, row["username"])
            conn.execute(
                "UPDATE users SET password_hash = ?, must_change_password = ?, auth_epoch = auth_epoch + 1"
                " WHERE username = ?",
                (hash_password(password), int(must_change_password), row["username"]),
            )
            epoch = conn.execute("SELECT auth_epoch FROM users WHERE username = ?", (row["username"],)).fetchone()[0]
        with self._lock:
            kept = self._sessions.get(keep_token or "")
            if kept is not None:
                kept.epoch = epoch
        return self.end_sessions_for(row["username"], keep_token=keep_token)

    def set_active(self, username: str, active: bool) -> List[str]:
        with self._db() as conn:
            row = self._require(conn, username)
            if not active and row["role"] == "admin" and self._active_admins_other_than(conn, row["username"]) == 0:
                raise AuthError("This is the only active administrator; it cannot be disabled.")
            conn.execute("UPDATE users SET active = ? WHERE username = ?", (int(active), row["username"]))
        return [] if active else self.end_sessions_for(row["username"])

    def set_role(self, username: str, role: str) -> None:
        if role not in ROLES:
            raise AuthError(f"Role must be one of: {', '.join(ROLES)}.")
        with self._db() as conn:
            row = self._require(conn, username)
            if role != "admin" and row["role"] == "admin" and self._active_admins_other_than(conn, row["username"]) == 0:
                raise AuthError("This is the only active administrator; it must stay an administrator.")
            conn.execute("UPDATE users SET role = ? WHERE username = ?", (role, row["username"]))

    def delete_user(self, username: str) -> List[str]:
        with self._db() as conn:
            row = self._require(conn, username)
            if row["role"] == "admin" and self._active_admins_other_than(conn, row["username"]) == 0:
                raise AuthError("This is the only active administrator; it cannot be deleted.")
            conn.execute("DELETE FROM users WHERE username = ?", (row["username"],))
        return self.end_sessions_for(row["username"])

    # -- sign-in --------------------------------------------------------------

    def authenticate(self, username: Any, password: Any, address: str) -> Tuple[Optional[Dict[str, Any]], int]:
        """Check credentials. Returns (user or None, retry_after_seconds).

        Throttling is applied to any name tried, existing or not, and unknown names
        still cost one hash, so responses do not reveal which accounts exist.
        """
        name = normalize_username(username)[:64]
        password = password if isinstance(password, str) else ""
        wait = self.throttle.retry_after(name, address)
        if wait:
            return None, wait
        with self._db() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (name,)).fetchone()
        if row is None:
            if self._dummy_hash is None:
                self._dummy_hash = hash_password(secrets.token_urlsafe(16))
            verify_password(password[:MAX_PASSWORD_LENGTH], self._dummy_hash)
            ok = False
        else:
            ok = verify_password(password[:MAX_PASSWORD_LENGTH], row["password_hash"]) and bool(row["active"])
        if not ok:
            self.throttle.record_failure(name, address)
            return None, 0
        self.throttle.record_success(name)
        with self._db() as conn:
            conn.execute("UPDATE users SET last_login_at = ? WHERE username = ?", (_now_iso(), name))
        return self.get_user(name), 0

    def start_session(self, username: str) -> str:
        user = self.get_user(username)
        if user is None:
            raise AuthError("No such account.")
        token = secrets.token_urlsafe(32)
        now = time.monotonic()
        with self._lock:
            self._expire()
            self._sessions[token] = _SignIn(user["username"], secrets.token_urlsafe(32), user["auth_epoch"], now, now)
        return token

    def rotate_session(self, token: str) -> Optional[str]:
        """Issue a new token for the same sign-in (keeps the workspace)."""
        with self._lock:
            old = self._sessions.pop(token, None)
            if old is None:
                return None
            new_token = secrets.token_urlsafe(32)
            old.last_seen = time.monotonic()
            self._sessions[new_token] = old
            return new_token

    def end_session(self, token: Optional[str]) -> Optional[str]:
        """Sign out. Returns the workspace id whose data should be erased."""
        with self._lock:
            entry = self._sessions.pop(token or "", None)
        return entry.workspace_id if entry else None

    def end_sessions_for(self, username: str, keep_token: Optional[str] = None) -> List[str]:
        name = normalize_username(username)
        with self._lock:
            tokens = [t for t, s in self._sessions.items() if s.username == name and t != keep_token]
            return [self._sessions.pop(t).workspace_id for t in tokens]

    def _expire(self) -> List[str]:
        now = time.monotonic()
        dead = [
            t
            for t, s in self._sessions.items()
            if now - s.last_seen > self.idle_seconds or now - s.created > self.max_age_seconds
        ]
        return [self._sessions.pop(t).workspace_id for t in dead]

    def resolve(self, token: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Optional[str], List[str]]:
        """Map a cookie token to (user, workspace_id, expired_workspaces).

        The account is re-read on every request, so disabling, deleting or demoting
        an account (here or with manage_users.py) takes effect immediately.
        """
        with self._lock:
            expired = self._expire()
            entry = self._sessions.get(token) if token and _TOKEN_RE.match(token) else None
        if entry is None:
            return None, None, expired
        user = self.get_user(entry.username)
        if user is None or not user["active"]:
            expired += self.end_sessions_for(entry.username)
            return None, None, expired
        if user["auth_epoch"] != entry.epoch:  # password changed since this sign-in
            with self._lock:
                if self._sessions.pop(token, None) is not None:
                    expired.append(entry.workspace_id)
            return None, None, expired
        with self._lock:
            entry.last_seen = time.monotonic()
        return user, entry.workspace_id, expired

    def active_session_count(self, username: str) -> int:
        name = normalize_username(username)
        with self._lock:
            return sum(1 for s in self._sessions.values() if s.username == name)

    # -- audit log ------------------------------------------------------------

    def audit(self, event: str, username: Optional[str] = None, address: Optional[str] = None, detail: str = "") -> None:
        clean = "".join(ch if ch.isprintable() else " " for ch in str(detail))[:500]
        with self._db() as conn:
            cur = conn.execute(
                "INSERT INTO audit_log (at, username, address, event, detail) VALUES (?, ?, ?, ?, ?)",
                (_now_iso(), (username or "")[:64] or None, (address or "")[:64] or None, event, clean),
            )
            if cur.lastrowid and cur.lastrowid % 1000 == 0:
                conn.execute(
                    "DELETE FROM audit_log WHERE id <= (SELECT MAX(id) FROM audit_log) - ?", (AUDIT_MAX_ROWS,)
                )

    def audit_events(self, limit: int = 200, username: Optional[str] = None) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 1000))
        with self._db() as conn:
            if username:
                rows = conn.execute(
                    "SELECT * FROM audit_log WHERE username = ? ORDER BY id DESC LIMIT ?",
                    (normalize_username(username), limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # -- first start ----------------------------------------------------------

    def ensure_initial_admin(self, out=None) -> Optional[str]:
        """Create the first administrator if there are no accounts yet.

        Uses STRATAFORGE_ADMIN_USERNAME / STRATAFORGE_ADMIN_PASSWORD when set. Otherwise
        a random password is generated, printed once, and must be changed at first
        sign-in. Returns the created username, or None if accounts already existed.
        """
        out = out or sys.stderr
        if self.user_count() > 0:
            return None
        username = check_username(os.environ.get("STRATAFORGE_ADMIN_USERNAME") or "admin")
        password = os.environ.get("STRATAFORGE_ADMIN_PASSWORD")
        if password:
            self.create_user(username, password, role="admin", created_by="environment")
            print(f"[StrataForge] Created administrator '{username}' from STRATAFORGE_ADMIN_PASSWORD.", file=out)
        else:
            password = generate_password()
            self.create_user(username, password, role="admin", must_change_password=True, created_by="first-start")
            bar = "=" * 72
            print(
                f"\n{bar}\n"
                "StrataForge: no accounts existed, so an administrator was created.\n"
                f"  Username: {username}\n"
                f"  One-time password: {password}\n"
                "You will be asked to choose a new password at first sign-in.\n"
                "This password is shown only once. Lost it? Run:\n"
                f"  python manage_users.py reset-password {username}\n"
                f"{bar}\n",
                file=out,
                flush=True,
            )
        self.audit("account_created", username=username, detail="first administrator")
        return username
