"""SQLite access helpers.

Phase 0 creates only the infrastructure tables: `llm_cache`, `embed_cache` and
`judge_log`. Memory tables (categories, nodes, ...) are added by memory/store.py
in Phase 2, and account/chat tables in Phase 4.
"""
from __future__ import annotations

import sqlite3
import threading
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
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class Database:
    """Thin thread-safe wrapper: one connection per thread, WAL mode."""

    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.conn().executescript(SCHEMA)

    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
            c.row_factory = sqlite3.Row
            if self.path != ":memory:":
                c.execute("PRAGMA journal_mode=WAL")
            self._local.conn = c
        return c

    def execute(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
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
