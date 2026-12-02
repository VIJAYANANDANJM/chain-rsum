"""SQLite access helpers.

Phase 0 creates only the infrastructure tables: `llm_cache`, `embed_cache` and
`judge_log`. Memory tables (categories, nodes, ...) are added by memory/store.py
in Phase 2, and account/chat tables in Phase 4.
"""
from __future__ import annotations

import sqlite3
import threading
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
    key         TEXT PRIMARY KEY,          -- sha256 of (provider, model, messages, params)
    provider    TEXT NOT NULL,
    model       TEXT NOT NULL,
    response    TEXT NOT NULL,             -- raw text returned by the model
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS embed_cache (
    key         TEXT PRIMARY KEY,          -- sha256 of (provider, model, text)
    model       TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    vector      BLOB NOT NULL,             -- float32 bytes
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Every judge decision (P_sel, P_suf, P_nbr) is logged here, so that a small
-- local judge can be distilled from these decisions later (future work).
CREATE TABLE IF NOT EXISTS judge_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_name TEXT NOT NULL,             -- P_sel | P_suf | P_nbr
    prompt      TEXT NOT NULL,             -- full rendered prompt sent to the model
    input_json  TEXT NOT NULL,             -- structured inputs (query, memory, candidate, ...)
    provider    TEXT NOT NULL,
    model       TEXT NOT NULL,
    raw_output  TEXT,                      -- raw model text (last attempt)
    output_json TEXT,                      -- parsed decision actually used
    parse_ok    INTEGER NOT NULL,          -- 0 if the safe fallback was used
    attempts    INTEGER NOT NULL,
    run_id      TEXT,                      -- eval run / chat session, if any
    profile     TEXT,                      -- memory profile (Live user / Lab sandbox); for deletion
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class Database:
    """Thin thread-safe wrapper: one connection per thread, WAL mode.

    - Writes are serialised by one process-wide lock (`write_lock`). SQLite allows a
      single writer anyway; serialising in Python avoids "database is locked" /
      snapshot errors when the web app writes from several threads at once.
    - ":memory:" databases are shared by all threads (named shared-cache memory DB),
      so a sandbox store behaves the same from any request thread.
    """

    def __init__(self, path: Path | str):
        self.path = str(path)
        self.write_lock = threading.RLock()
        self._local = threading.local()
        if self.path == ":memory:":
            self._uri = f"file:mem-{uuid.uuid4().hex}?mode=memory&cache=shared"
            self._keeper = self._connect()  # keeps the shared memory DB alive
        else:
            self._uri = None
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.write_lock:
            self.conn().executescript(SCHEMA)
            self._migrate()

    def _connect(self) -> sqlite3.Connection:
        if self._uri:
            c = sqlite3.connect(self._uri, uri=True, check_same_thread=False, timeout=30)
        else:
            c = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
            c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA foreign_keys = ON")  # per connection in SQLite (app tables cascade)
        c.row_factory = sqlite3.Row
        return c

    def _migrate(self) -> None:
        """Additive column migrations for databases created by older versions."""
        cols = {r["name"] for r in self.conn().execute("PRAGMA table_info(judge_log)")}
        if "profile" not in cols:
            self.conn().execute("ALTER TABLE judge_log ADD COLUMN profile TEXT")
        self.conn().execute("CREATE INDEX IF NOT EXISTS idx_judge_profile ON judge_log(profile)")
        self.conn().commit()

    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = self._local.conn = self._connect()
        return c

    def execute(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self.write_lock:
            c = self.conn()
            cur = c.execute(sql, params)
            c.commit()
            return cur

    def query_one(self, sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
        return self.conn().execute(sql, params).fetchone()

    def query_all(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        return self.conn().execute(sql, params).fetchall()


_default_db: Database | None = None


def get_db() -> Database:
    global _default_db
    if _default_db is None:
        from .config import get_settings

        _default_db = Database(get_settings().database_path)
    return _default_db
