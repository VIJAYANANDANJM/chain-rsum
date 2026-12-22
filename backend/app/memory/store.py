"""MemoryStore: categories + append-only chains of versioned nodes, per profile.

Persisted in SQLite (same DB file as the caches). Vectors are float32 BLOBs and
searched with numpy. A "profile" is one simulated user (an app user, or one
benchmark dialogue).

Append-only guarantee: there is no method that changes a node's text, and
UNIQUE(profile, category, version) makes a second write of the same version fail.
"""
from __future__ import annotations

import json
import threading

import numpy as np

from ..db import Database
from .models import SEP, Category, Node

SCHEMA = """
CREATE TABLE IF NOT EXISTS categories (
    profile         TEXT NOT NULL,
    name            TEXT NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    embedding       BLOB,
    embed_model     TEXT,
    created_session TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    parent          TEXT,                     -- Phase 4d: parent category (subtopics)
    status          TEXT NOT NULL DEFAULT 'active',  -- active | split | merged
    merged_into     TEXT,
    checked_version INTEGER NOT NULL DEFAULT 0,      -- split-check cooldown
    PRIMARY KEY (profile, name)
);

CREATE TABLE IF NOT EXISTS nodes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    profile     TEXT NOT NULL,
    category    TEXT NOT NULL,
    version     INTEGER NOT NULL,
    session_id  TEXT NOT NULL,
    text        TEXT NOT NULL,
    delta       TEXT NOT NULL DEFAULT '',
    embedding   BLOB,
    embed_model TEXT,
    source_refs TEXT NOT NULL DEFAULT '[]',
    shared_with TEXT NOT NULL DEFAULT '[]',
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (profile, category, version)
);
CREATE INDEX IF NOT EXISTS idx_nodes_profile ON nodes(profile, category, version);

-- Opaque engine state (e.g. Rsum's global memory) per profile and engine.
CREATE TABLE IF NOT EXISTS engine_state (
    profile     TEXT NOT NULL,
    engine      TEXT NOT NULL,
    state       TEXT NOT NULL,
    updated_at  TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (profile, engine)
);
"""


_PROFILE_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_PROFILE_LOCKS_GUARD = threading.Lock()


def _blob(v: np.ndarray | None) -> bytes | None:
    return None if v is None else np.asarray(v, dtype=np.float32).tobytes()


def _vec(b: bytes | None) -> np.ndarray | None:
    return None if b is None else np.frombuffer(b, dtype=np.float32)


def _sid(s: str):
    return int(s) if s.lstrip("-").isdigit() else s


class MemoryStore:
    def __init__(self, db: Database, profile: str, embed_model: str = ""):
        self.db = db
        self.profile = profile
        self.embed_model = embed_model
        with db.write_lock:
            db.conn().executescript(SCHEMA)
            cols = {r["name"] for r in db.conn().execute("PRAGMA table_info(categories)")}
            for col, ddl in (
                ("parent", "TEXT"),
                ("status", "TEXT NOT NULL DEFAULT 'active'"),
                ("merged_into", "TEXT"),
                ("checked_version", "INTEGER NOT NULL DEFAULT 0"),
            ):
                if col not in cols:  # additive migration for pre-D4 databases
                    db.conn().execute(f"ALTER TABLE categories ADD COLUMN {col} {ddl}")
            db.conn().commit()

    def stored_embed_models(self) -> set[str]:
        """Distinct non-empty embedding model ids stored for this profile."""
        models: set[str] = set()
        for table in ("categories", "nodes"):
            rows = self.db.query_all(
                f"SELECT DISTINCT embed_model FROM {table} "
                "WHERE profile=? AND embed_model IS NOT NULL AND embed_model != ''",
                (self.profile,),
            )
            models.update(r["embed_model"] for r in rows)
        return models

    def check_embed_model(self, embed_model: str | None = None) -> None:
        """Fail loudly if stored vectors were written with a different embedding model."""
        current = self.embed_model if embed_model is None else embed_model
        if not current:
            return
        stored = self.stored_embed_models()
        if stored and stored != {current}:
            raise ValueError(
                f"Embedding model mismatch for profile {self.profile!r}: stored vectors use "
                f"{sorted(stored)}, but current embedder is {current!r}. "
                "Re-embed memory or switch EMBED_PROVIDER/EMBED_MODEL back."
            )

    # ------------------------------------------------------------ categories
    def _row_to_category(self, r) -> Category:
        return Category(
            r["name"], r["description"], _vec(r["embedding"]),
            _sid(r["created_session"]) if r["created_session"] else None,
            parent=r["parent"], status=r["status"] or "active",
            merged_into=r["merged_into"], checked_version=r["checked_version"] or 0,
        )

    def categories(self, active_only: bool = False) -> list[Category]:
        """All categories, or only the active leaves (what writing and P_sel use)."""
        sql = "SELECT * FROM categories WHERE profile=?"
        if active_only:
            sql += " AND status='active'"
        rows = self.db.query_all(sql + " ORDER BY rowid", (self.profile,))
        return [self._row_to_category(r) for r in rows]

    def category(self, name: str) -> Category | None:
        r = self.db.query_one("SELECT * FROM categories WHERE profile=? AND name=?", (self.profile, name))
        return self._row_to_category(r) if r else None

    def children(self, name: str, active_only: bool = False) -> list[Category]:
        sql = "SELECT * FROM categories WHERE profile=? AND parent=?"
        if active_only:
            sql += " AND status='active'"
        return [
            self._row_to_category(r)
            for r in self.db.query_all(sql + " ORDER BY rowid", (self.profile, name))
        ]

    def set_status(self, name: str, status: str, merged_into: str | None = None) -> None:
        self.db.execute(
            "UPDATE categories SET status=?, merged_into=? WHERE profile=? AND name=?",
            (status, merged_into, self.profile, name),
        )

    def set_checked(self, name: str, version: int) -> None:
        self.db.execute(
            "UPDATE categories SET checked_version=? WHERE profile=? AND name=?",
            (version, self.profile, name),
        )

    def category_names(self) -> list[str]:
        return [c.name for c in self.categories()]

    def add_category(self, cat: Category) -> None:
        self.db.execute(
            "INSERT OR IGNORE INTO categories(profile, name, description, embedding, embed_model, "
            "created_session, parent, status, merged_into, checked_version) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                self.profile, cat.name, cat.description, _blob(cat.embedding), self.embed_model,
                None if cat.created_session is None else str(cat.created_session), cat.parent,
                cat.status, cat.merged_into, cat.checked_version,
            ),
        )

    # ----------------------------------------------------------------- nodes
    def _row_to_node(self, r) -> Node:
        return Node(category=r["category"], version=r["version"], session_id=_sid(r["session_id"]),
                    text=r["text"], delta=r["delta"], embedding=_vec(r["embedding"]),
                    source_refs=json.loads(r["source_refs"]), shared_with=json.loads(r["shared_with"]),
                    created_at=r["created_at"])

    def chain(self, category: str) -> list[Node]:
        """All versions of one category, oldest first."""
        rows = self.db.query_all(
            "SELECT * FROM nodes WHERE profile=? AND category=? ORDER BY version",
            (self.profile, category))
        return [self._row_to_node(r) for r in rows]

    def chains(self) -> dict[str, list[Node]]:
        out: dict[str, list[Node]] = {c: [] for c in self.category_names()}
        for r in self.db.query_all(
                "SELECT * FROM nodes WHERE profile=? ORDER BY category, version", (self.profile,)):
            out.setdefault(r["category"], []).append(self._row_to_node(r))
        return out

    def last_node(self, category: str) -> Node | None:
        r = self.db.query_one(
            "SELECT * FROM nodes WHERE profile=? AND category=? ORDER BY version DESC LIMIT 1",
            (self.profile, category))
        return self._row_to_node(r) if r else None

    def get(self, node_id: str) -> Node | None:
        category, _, version = node_id.rpartition("#")
        r = self.db.query_one(
            "SELECT * FROM nodes WHERE profile=? AND category=? AND version=?",
            (self.profile, category, int(version)))
        return self._row_to_node(r) if r else None

    def append(self, node: Node) -> Node:
        """Append a new version to its chain. The version (len(chain)+1) is computed
        inside the INSERT itself, so concurrent writers can never get the same
        version; existing nodes are never modified."""
        with self.db.write_lock:
            cur = self.db.execute(
                "INSERT INTO nodes(profile, category, version, session_id, text, delta, embedding, "
                "embed_model, source_refs, shared_with) "
                "SELECT ?, ?, COALESCE(MAX(version), 0) + 1, ?, ?, ?, ?, ?, ?, ? "
                "FROM nodes WHERE profile=? AND category=?",
                (self.profile, node.category, str(node.session_id), node.text, node.delta,
                 _blob(node.embedding), self.embed_model, json.dumps(node.source_refs),
                 json.dumps(node.shared_with), self.profile, node.category))
            node.version = self.db.query_one("SELECT version FROM nodes WHERE id=?",
                                             (cur.lastrowid,))["version"]
        return node

    def profile_lock(self) -> threading.Lock:
        """Lock held for a whole write path run on this profile, so two writes for the
        same user (e.g. Live auto-write and "Save to memory now") run one after another."""
        key = (self.db.path, self.profile)
        with _PROFILE_LOCKS_GUARD:
            return _PROFILE_LOCKS.setdefault(key, threading.Lock())

    def neighbors(self, node: Node) -> list[Node]:
        """Older and newer versions adjacent to `node` (R5), following the category tree:
        a subtopic's v1 continues from its parent's last version (the split point), and a
        split parent's last version continues into each subtopic's v1."""
        rows = self.db.query_all(
            "SELECT * FROM nodes WHERE profile=? AND category=? AND version IN (?,?) ORDER BY version",
            (self.profile, node.category, node.version - 1, node.version + 1))
        out = [self._row_to_node(r) for r in rows]
        cat = self.category(node.category)
        if cat is None:
            return out
        if node.version == 1 and cat.parent:
            split_point = self.last_node(cat.parent)
            if split_point:
                out.insert(0, split_point)
        if cat.status == "split" and not any(n.version > node.version for n in out):
            for child in self.children(cat.name):
                first = self.get(f"{child.name}#1")
                if first:
                    out.append(first)
        return out

    def shared_links(self, node: Node) -> list[Node]:
        """Nodes in other chains that share facts/semantics with `node` (R6 shared-node jump).

        Prefers same-session links when present, falls back to the latest node in a
        linked category, and follows reverse links recorded by later sessions.
        """
        out: list[Node] = []
        seen: set[str] = {node.node_id}
        for cat in node.shared_with:
            r = self.db.query_one(
                "SELECT * FROM nodes WHERE profile=? AND category=? AND session_id=? "
                "ORDER BY version DESC LIMIT 1", (self.profile, cat, str(node.session_id)))
            if r is None:
                r = self.db.query_one(
                    "SELECT * FROM nodes WHERE profile=? AND category=? ORDER BY version DESC LIMIT 1",
                    (self.profile, cat))
            if r:
                target = self._row_to_node(r)
                if target.node_id not in seen:
                    seen.add(target.node_id)
                    out.append(target)

        # Reverse links: later nodes whose shared_with points back to node.category.
        rows = self.db.query_all(
            "SELECT * FROM nodes WHERE profile=? AND category!=? AND shared_with LIKE ? "
            "ORDER BY id DESC",
            (self.profile, node.category, f'%"{node.category}"%'),
        )
        seen_rev_cats: set[str] = set()
        for r in rows:
            cand = self._row_to_node(r)
            if node.category in cand.shared_with and cand.category not in seen_rev_cats:
                seen_rev_cats.add(cand.category)
                if cand.node_id not in seen:
                    seen.add(cand.node_id)
                    out.append(cand)
        return out

    def node_count(self) -> int:
        r = self.db.query_one("SELECT COUNT(*) AS n FROM nodes WHERE profile=?", (self.profile,))
        return r["n"]

    # --------------------------------------------------------- engine state
    def save_engine_state(self, engine: str, state: dict) -> None:
        self.db.execute(
            "INSERT INTO engine_state(profile, engine, state) VALUES (?,?,?) "
            "ON CONFLICT(profile, engine) DO UPDATE SET state=excluded.state, "
            "updated_at=datetime('now')", (self.profile, engine, json.dumps(state)))

    def load_engine_state(self, engine: str) -> dict | None:
        r = self.db.query_one("SELECT state FROM engine_state WHERE profile=? AND engine=?",
                              (self.profile, engine))
        return json.loads(r["state"]) if r else None

    # ---------------------------------------------------------- maintenance
    def delete_all(self) -> None:
        """'Delete my memory': wipe this profile's categories, chains, engine state and
        logged judge decisions (which contain the user's messages).

        Note: shared local `llm_cache` / `embed_cache` tables are retained because they
        are keyed by request hash across profiles for quota efficiency and reproducibility.
        """
        for t in ("nodes", "categories", "engine_state", "judge_log"):
            self.db.execute(f"DELETE FROM {t} WHERE profile=?", (self.profile,))

    def export(self) -> dict:
        return {
            "profile": self.profile,
            "embed_model": self.embed_model,
            "categories": [
                {
                    "name": c.name,
                    "description": c.description,
                    "parent": c.parent,
                    "status": c.status,
                    "merged_into": c.merged_into,
                }
                for c in self.categories()
            ],
            "chains": {k: [n.to_dict() for n in v] for k, v in self.chains().items()},
        }
