"""Per-sign-in, in-memory storage for uploaded datasets and model runs.

Each sign-in gets its own private workspace (see app/auth.py), so one person
cannot see, download or purge another person's data. Signing out erases it. Storage stays in RAM only, but
it is bounded: idle sessions expire, each session keeps a limited number of datasets
and runs, and a global memory budget evicts the least recently used data first.

Limits can be tuned with environment variables:
  STRATAFORGE_SESSION_TTL_MINUTES   idle minutes before a session is erased (default 120)
  STRATAFORGE_MAX_SESSIONS          sessions kept at once (default 100)
  STRATAFORGE_MAX_DATASETS          datasets kept per session (default 10)
  STRATAFORGE_MAX_RUNS              model runs kept per session (default 50)
  STRATAFORGE_MAX_STORE_MB          total memory budget across all sessions (default 2048)
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd



def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
        return value if value > 0 else default
    except ValueError:
        return default


def estimate_bytes(*objects: Any) -> int:
    """Rough memory footprint of stored bytes and DataFrames (used for the global budget)."""
    total = 0
    for obj in objects:
        if isinstance(obj, (bytes, bytearray)):
            total += len(obj)
        elif isinstance(obj, pd.DataFrame):
            total += int(obj.memory_usage(index=True, deep=True).sum())
    return total


@dataclass
class _Session:
    datasets: "OrderedDict[str, Dict[str, Any]]" = field(default_factory=OrderedDict)
    runs: "OrderedDict[str, Dict[str, Any]]" = field(default_factory=OrderedDict)
    sizes: Dict[str, int] = field(default_factory=dict)
    last_seen: float = field(default_factory=time.monotonic)

    def bytes_used(self) -> int:
        return sum(self.sizes.values())


class SessionStore:
    def __init__(
        self,
        ttl_seconds: Optional[float] = None,
        max_sessions: Optional[int] = None,
        max_datasets: Optional[int] = None,
        max_runs: Optional[int] = None,
        max_bytes: Optional[int] = None,
    ) -> None:
        self.ttl_seconds = ttl_seconds if ttl_seconds is not None else _env_int("STRATAFORGE_SESSION_TTL_MINUTES", 120) * 60
        self.max_sessions = max_sessions or _env_int("STRATAFORGE_MAX_SESSIONS", 100)
        self.max_datasets = max_datasets or _env_int("STRATAFORGE_MAX_DATASETS", 10)
        self.max_runs = max_runs or _env_int("STRATAFORGE_MAX_RUNS", 50)
        self.max_bytes = max_bytes or _env_int("STRATAFORGE_MAX_STORE_MB", 2048) * 1024 * 1024
        self._sessions: "OrderedDict[str, _Session]" = OrderedDict()
        # Endpoints run in a thread pool, so every access goes through this lock
        self._lock = threading.RLock()

    # -- internal helpers (call with the lock held) ---------------------------

    def _expire_idle(self) -> None:
        cutoff = time.monotonic() - self.ttl_seconds
        for sid in [s for s, sess in self._sessions.items() if sess.last_seen < cutoff]:
            del self._sessions[sid]

    def _touch(self, sid: str, create: bool) -> Optional[_Session]:
        self._expire_idle()
        sess = self._sessions.get(sid)
        if sess is None:
            if not create:
                return None
            sess = _Session()
            self._sessions[sid] = sess
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)  # least recently used session
        sess.last_seen = time.monotonic()
        self._sessions.move_to_end(sid)
        return sess

    def _drop(self, sess: _Session, key: str) -> None:
        sess.datasets.pop(key, None)
        sess.runs.pop(key, None)
        sess.sizes.pop(key, None)

    def _enforce_memory_budget(self, protect: str) -> None:
        """Evict the oldest items of the least recently used sessions until under budget."""
        while sum(s.bytes_used() for s in self._sessions.values()) > self.max_bytes:
            evicted = False
            for sess in self._sessions.values():  # least recently used first
                for key in list(sess.runs) + list(sess.datasets):
                    if key != protect:
                        self._drop(sess, key)
                        evicted = True
                        break
                if evicted:
                    break
            if not evicted:
                return  # only the item just stored remains; keep it

    # -- public API -----------------------------------------------------------

    def add_dataset(self, sid: str, dataset_id: str, entry: Dict[str, Any]) -> None:
        with self._lock:
            sess = self._touch(sid, create=True)
            sess.datasets[dataset_id] = entry
            sess.sizes[dataset_id] = estimate_bytes(entry.get("raw"), entry.get("df"))
            while len(sess.datasets) > self.max_datasets:
                self._drop(sess, next(iter(sess.datasets)))
            self._enforce_memory_budget(protect=dataset_id)

    def get_dataset(self, sid: str, dataset_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            sess = self._touch(sid, create=False)
            if sess is None or dataset_id not in sess.datasets:
                return None
            sess.datasets.move_to_end(dataset_id)
            return sess.datasets[dataset_id]

    def add_run(self, sid: str, run_id: str, entry: Dict[str, Any]) -> None:
        with self._lock:
            sess = self._touch(sid, create=True)
            sess.runs[run_id] = entry
            sess.sizes[run_id] = estimate_bytes(entry.get("out_df"), (entry.get("model") or {}).get("model"))
            while len(sess.runs) > self.max_runs:
                self._drop(sess, next(iter(sess.runs)))
            self._enforce_memory_budget(protect=run_id)

    def get_run(self, sid: str, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            sess = self._touch(sid, create=False)
            if sess is None or run_id not in sess.runs:
                return None
            return sess.runs[run_id]

    def list_runs(self, sid: str) -> List[Dict[str, Any]]:
        """This session's runs, newest first."""
        with self._lock:
            sess = self._touch(sid, create=False)
            return list(reversed(sess.runs.values())) if sess else []

    def purge(self, sid: str) -> Dict[str, int]:
        """Erase everything stored for one session; other sessions are untouched."""
        with self._lock:
            sess = self._sessions.pop(sid, None)
            if sess is None:
                return {"datasets": 0, "runs": 0}
            return {"datasets": len(sess.datasets), "runs": len(sess.runs)}

    def stats(self) -> Dict[str, int]:
        with self._lock:
            self._expire_idle()
            return {
                "sessions": len(self._sessions),
                "datasets": sum(len(s.datasets) for s in self._sessions.values()),
                "runs": sum(len(s.runs) for s in self._sessions.values()),
                "bytes": sum(s.bytes_used() for s in self._sessions.values()),
            }
