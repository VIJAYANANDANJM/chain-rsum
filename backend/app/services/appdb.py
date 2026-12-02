"""Web-app tables: accounts, login tokens, memory profiles, chats and messages.

Memory itself (categories, nodes, engine_state) lives in memory/store.py, keyed by
profile id. Profile ids: "live:<user_id>" (one per user, created on registration)
and "lab:<user_id>:<n>" (Lab sandboxes). Live and Lab never share a profile.
"""
from __future__ import annotations

from ..db import Database

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS auth_tokens (
    token_hash  TEXT PRIMARY KEY,           -- sha256 of the cookie value
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    expires_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS profiles (
    id          TEXT PRIMARY KEY,           -- live:<uid> | lab:<uid>:<n>
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    mode        TEXT NOT NULL CHECK (mode IN ('live', 'lab')),
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chats (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    mode            TEXT NOT NULL CHECK (mode IN ('live', 'lab')),
    profile_id      TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    title           TEXT NOT NULL DEFAULT 'New chat',
    provider        TEXT,
    model           TEXT,
    engine          TEXT,                   -- Lab: last engine spec used ('compare' allowed)
    written_upto_id INTEGER NOT NULL DEFAULT 0,  -- last message id already written to memory
    session_count   INTEGER NOT NULL DEFAULT 0,  -- memory sessions written from this chat
    write_status    TEXT NOT NULL DEFAULT 'idle', -- idle|queued|writing|done|error
    last_write      TEXT,                   -- JSON summary of the last write (for the toast)
    ended           INTEGER NOT NULL DEFAULT 0,  -- Lab: session ended explicitly
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_chats_user ON chats(user_id, mode, updated_at);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id     INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    engine      TEXT,                       -- assistant: engine spec that produced it
    reply_to    INTEGER,                    -- assistant: the user message it answers
    provider    TEXT,
    model       TEXT,
    usage       TEXT,                       -- JSON meter summary
    retrieval   TEXT,                       -- JSON list of memory items used
    trace       TEXT,                       -- JSON trace events
    error       TEXT,
    latency_ms  INTEGER,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);

-- Full trace of every memory write (Inspector "Write trace" tab).
CREATE TABLE IF NOT EXISTS write_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_id  TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    chat_id     INTEGER,                    -- kept even if the chat is deleted later
    session_id  TEXT NOT NULL,
    engine      TEXT NOT NULL,
    status      TEXT NOT NULL,              -- done | error
    events      TEXT NOT NULL,              -- JSON trace events
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_write_logs_profile ON write_logs(profile_id, id);
"""


def init_app_tables(db: Database) -> None:
    with db.write_lock:
        db.conn().execute("PRAGMA foreign_keys = ON")
        db.conn().executescript(SCHEMA)


def live_profile_id(user_id: int) -> str:
    return f"live:{user_id}"
