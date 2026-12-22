"""Chat service: chats, streaming replies, Compare, and memory writes for Live/Lab.

Live: engine is always ChainRsum (full); one memory profile per user; a chat's new
messages are written to memory automatically (other chats on new chat / chat switch,
idle sweep, or "Save to memory now").
Lab: any engine spec (rsum, chainrsum, chainrsum:V4, ...) or Compare (several engines
answer the same message); End session writes the transcript to Rsum and ChainRsum
of the chat's sandbox profile.

Every public method that streams returns an iterator of {"event": str, "data": dict}.
"""
from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterator

from ..config import Settings
from ..db import Database
from ..dialogue import ASSISTANT, USER, Session, Turn, chunk_session, trim_context
from ..engines import ChainRsumEngine, FlatRAGEngine, make_engine, parse_engine_name
from ..engines.base import Reply
from ..llm.base import LLMError
from ..llm.cache import replay_only
from ..memory.store import MemoryStore
from ..presets import get_preset
from ..trace import Trace
from .appdb import init_app_tables, live_profile_id
from .models import ModelRegistry

LIVE_ENGINE = "chainrsum"
LAB_WRITE_ENGINES = ["rsum", "chainrsum"]   # every Lab profile keeps both memories
DEFAULT_COMPARE = ["rsum", "chainrsum"]
PRESET_ENGINE = "preset"  # assistant turns that belong to a scripted/imported transcript


class NotFound(LookupError):
    pass


class BadRequest(ValueError):
    pass


def _row(r) -> dict:
    d = dict(r)
    for k in ("usage", "retrieval", "trace", "last_write"):
        if k in d and isinstance(d[k], str):
            try:
                d[k] = json.loads(d[k])
            except json.JSONDecodeError:
                pass
    return d


class ChatService:
    def __init__(self, settings: Settings, db: Database, registry: ModelRegistry,
                 embedder_factory: Callable[[], object], inline_writes: bool = False):
        self.s = settings
        self.db = db
        self.registry = registry
        self._embedder_factory = embedder_factory
        self._embedder = None
        self._emb_lock = threading.Lock()
        self._chat_locks: dict[int, threading.Lock] = {}
        self._chat_locks_guard = threading.Lock()
        self.inline_writes = inline_writes
        self._pool = None if inline_writes else ThreadPoolExecutor(2, thread_name_prefix="memwrite")
        init_app_tables(db)

    # ---------------------------------------------------------------- infra
    @property
    def embedder(self):
        with self._emb_lock:
            if self._embedder is None:
                self._embedder = self._embedder_factory()
            return self._embedder

    def _chat_lock(self, chat_id: int) -> threading.Lock:
        with self._chat_locks_guard:
            return self._chat_locks.setdefault(chat_id, threading.Lock())

    def _store(self, profile_id: str) -> MemoryStore:
        return MemoryStore(self.db, profile_id, embed_model=getattr(self.embedder, "model", ""))

    def _engine(self, profile_id: str, spec: str, llm, chat_id: int):
        name, _ = parse_engine_name(spec)
        if name == ChainRsumEngine.name:
            return make_engine(spec, llm, embedder=self.embedder, store=self._store(profile_id),
                               log_db=self.db, run_id=f"chat:{chat_id}")
        kw = {"embedder": self.embedder} if name == FlatRAGEngine.name else {}
        eng = make_engine(spec, llm, **kw)
        state = MemoryStore(self.db, profile_id).load_engine_state(name)
        if state:
            eng.load_state(state)
        return eng

    # -------------------------------------------------------------- profiles
    def _check_profile(self, user: dict, profile_id: str, mode: str) -> None:
        r = self.db.query_one("SELECT mode FROM profiles WHERE id=? AND user_id=?",
                              (profile_id, user["id"]))
        if r is None or r["mode"] != mode:
            raise NotFound("profile not found")

    def lab_profiles(self, user: dict) -> list[dict]:
        rows = self.db.query_all(
            "SELECT p.id, p.name, p.created_at, (SELECT COUNT(*) FROM chats c WHERE c.profile_id=p.id) "
            "AS chats FROM profiles p WHERE p.user_id=? AND p.mode='lab' ORDER BY p.created_at",
            (user["id"],))
        return [dict(r) for r in rows]

    def create_lab_profile(self, user: dict, name: str) -> dict:
        name = (name or "").strip()[:60] or "Sandbox"
        pid = f"lab:{user['id']}:{uuid.uuid4().hex[:8]}"
        self.db.execute("INSERT INTO profiles(id, user_id, mode, name) VALUES (?,?,?,?)",
                        (pid, user["id"], "lab", name))
        return {"id": pid, "name": name, "chats": 0}

    def delete_lab_profile(self, user: dict, profile_id: str) -> None:
        self._check_profile(user, profile_id, "lab")
        self._store(profile_id).delete_all()
        self.db.execute("DELETE FROM profiles WHERE id=?", (profile_id,))

    # ----------------------------------------------------------------- chats
    def list_chats(self, user: dict, mode: str, profile_id: str | None = None,
                   q: str | None = None) -> list[dict]:
        sql = ("SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.chat_id=c.id) AS message_count, "
               "(SELECT COUNT(*) FROM messages m WHERE m.chat_id=c.id AND m.id > c.written_upto_id) "
               "AS unwritten FROM chats c WHERE c.user_id=? AND c.mode=?")
        args: list = [user["id"], mode]
        if profile_id:
            sql += " AND c.profile_id=?"
            args.append(profile_id)
        if q:
            sql += (" AND (c.title LIKE ? OR EXISTS (SELECT 1 FROM messages m WHERE m.chat_id=c.id "
                    "AND m.content LIKE ?))")
            args += [f"%{q}%", f"%{q}%"]
        sql += " ORDER BY c.updated_at DESC, c.id DESC"
        return [_row(r) for r in self.db.query_all(sql, tuple(args))]

    def get_chat(self, user: dict, chat_id: int) -> dict:
        r = self.db.query_one("SELECT * FROM chats WHERE id=? AND user_id=?", (chat_id, user["id"]))
        if r is None:
            raise NotFound("chat not found")
        return _row(r)

    def create_chat(self, user: dict, mode: str, profile_id: str | None = None,
                    title: str = "New chat") -> dict:
        if mode == "live":
            profile_id = live_profile_id(user["id"])
        elif mode == "lab":
            if not profile_id:
                raise BadRequest("Lab chats need a profile_id")
            self._check_profile(user, profile_id, "lab")
        else:
            raise BadRequest("mode must be 'live' or 'lab'")
        cur = self.db.execute("INSERT INTO chats(user_id, mode, profile_id, title) VALUES (?,?,?,?)",
                              (user["id"], mode, profile_id, title))
        if mode == "live":
            self.queue_unwritten(user, exclude=cur.lastrowid)  # starting a new chat = switching
        return self.get_chat(user, cur.lastrowid)

    def open_chat(self, user: dict, chat_id: int) -> dict:
        """Called when the user switches to a chat: Live writes the other chats."""
        chat = self.get_chat(user, chat_id)
        if chat["mode"] == "live":
            self.queue_unwritten(user, exclude=chat_id)
        return chat

    def rename_chat(self, user: dict, chat_id: int, title: str) -> dict:
        self.get_chat(user, chat_id)
        title = title.strip()[:120] or "Untitled chat"
        self.db.execute("UPDATE chats SET title=? WHERE id=?", (title, chat_id))
        return self.get_chat(user, chat_id)

    def delete_chat(self, user: dict, chat_id: int) -> None:
        """Deletes the transcript. Memory already learned from it stays (by design;
        'Delete my memory' removes memory)."""
        self.get_chat(user, chat_id)
        self.db.execute("DELETE FROM chats WHERE id=?", (chat_id,))

    def messages(self, user: dict, chat_id: int) -> list[dict]:
        self.get_chat(user, chat_id)
        return [_row(r) for r in self.db.query_all(
            "SELECT * FROM messages WHERE chat_id=? ORDER BY id", (chat_id,))]

    # -------------------------------------------------------------- context
    def _turns(self, chat_id: int, spec: str, after_id: int = 0) -> tuple[list[Turn], int]:
        """User turns plus, for each, the reply by `spec` (else any successful reply).
        Scripted/imported transcript turns (engine 'preset') stay verbatim in order.
        Returns (turns, last message id included)."""
        rows = self.db.query_all(
            "SELECT id, role, content, engine, reply_to, error FROM messages "
            "WHERE chat_id=? AND id>? ORDER BY id", (chat_id, after_id))
        replies: dict[int, list] = {}
        for r in rows:
            if (r["role"] == "assistant" and r["engine"] != PRESET_ENGINE
                    and not r["error"] and r["content"]):
                replies.setdefault(r["reply_to"], []).append(r)
        turns, last = [], after_id
        for r in rows:
            last = max(last, r["id"])
            if r["role"] != "user":
                if r["engine"] == PRESET_ENGINE:
                    turns.append(Turn(ASSISTANT, r["content"]))
                continue
            turns.append(Turn(USER, r["content"]))
            cands = replies.get(r["id"], [])
            pick = next((x for x in cands if x["engine"] == spec), cands[0] if cands else None)
            if pick:
                turns.append(Turn(ASSISTANT, pick["content"]))
        return turns, last

    # ------------------------------------------------------------- replying
    def send(self, user: dict, chat_id: int, content: str, provider: str | None = None,
             model: str | None = None, engine: str | None = None,
             compare: list[str] | None = None, replay: bool = False) -> Iterator[dict]:
        chat = self.get_chat(user, chat_id)
        content = (content or "").strip()
        if not content:
            raise BadRequest("empty message")
        if chat["mode"] == "live":
            specs = [LIVE_ENGINE]
        else:
            spec = engine or chat["engine"] or "chainrsum"
            specs = (compare or DEFAULT_COMPARE) if spec == "compare" else [spec]
            for sp in specs:
                try:
                    parse_engine_name(sp)
                except ValueError as e:
                    raise BadRequest(str(e)) from None
        provider, model = provider or chat["provider"], model or chat["model"]
        try:
            llm = self.registry.get(provider, model)
        except ValueError as e:
            raise BadRequest(str(e)) from None

        cur = self.db.execute(
            "INSERT INTO messages(chat_id, role, content) VALUES (?,?,?)", (chat_id, "user", content))
        user_msg_id = cur.lastrowid
        title = chat["title"] if chat["title"] != "New chat" else (content[:60] + ("…" if len(content) > 60 else ""))
        self.db.execute(
            "UPDATE chats SET title=?, provider=?, model=?, engine=?, updated_at=datetime('now') WHERE id=?",
            (title, llm.provider, llm.model,
             (engine or chat["engine"]) if chat["mode"] == "lab" else LIVE_ENGINE, chat_id))
        if chat["mode"] == "live":
            self.queue_unwritten(user, exclude=chat_id)

        yield {"event": "user_message", "data": {"id": user_msg_id, "content": content,
                                                  "title": title, "engines": specs,
                                                  "provider": llm.provider, "model": llm.model}}
        events: queue.Queue = queue.Queue()

        def _answer(spec: str, t0: float) -> None:
            turns, _ = self._turns(chat_id, spec)
            ctx = trim_context(turns, self.s.context_max_tokens)
            eng = self._engine(chat["profile_id"], spec, llm, chat_id)
            trace = Trace(sink=lambda ev: events.put(("trace", spec, ev)))
            for item in eng.respond_stream(ctx, trace):
                if isinstance(item, Reply):
                    row = self._save_reply(chat_id, user_msg_id, spec, llm, item,
                                           int((time.perf_counter() - t0) * 1000))
                    events.put(("reply", spec, row))
                else:
                    events.put(("token", spec, item))

        def run(spec: str) -> None:
            t0 = time.perf_counter()
            try:
                with replay_only(replay):
                    _answer(spec, t0)
            except LLMError as e:
                status = self.registry.mark(llm.provider, llm.model, e)
                row = self._save_error(chat_id, user_msg_id, spec, llm, str(e))
                events.put(("error", spec, {"message": str(e)[:300], "daily": e.daily,
                                            "model_status": status, "provider": llm.provider,
                                            "model": llm.model, "message_id": row["id"]}))
            except Exception as e:  # noqa: BLE001 - report, never kill the stream
                row = self._save_error(chat_id, user_msg_id, spec, llm, f"internal error: {e}")
                events.put(("error", spec, {"message": f"internal error: {type(e).__name__}",
                                            "daily": False, "message_id": row["id"]}))
            finally:
                events.put(("end", spec, None))

        threads = [threading.Thread(target=run, args=(sp,), daemon=True) for sp in specs]
        for t in threads:
            t.start()
        finished = 0
        while finished < len(specs):
            kind, spec, data = events.get()
            if kind == "end":
                finished += 1
                continue
            if kind == "token":
                yield {"event": "token", "data": {"engine": spec, "text": data}}
            elif kind == "trace":
                yield {"event": "trace", "data": {"engine": spec, **data}}
            elif kind == "reply":
                yield {"event": "reply", "data": {"engine": spec, "message": data}}
            else:
                yield {"event": "error", "data": {"engine": spec, **data}}
        yield {"event": "done", "data": {"chat_id": chat_id}}

    def _save_reply(self, chat_id, reply_to, spec, llm, reply: Reply, latency_ms: int) -> dict:
        cur = self.db.execute(
            "INSERT INTO messages(chat_id, role, content, engine, reply_to, provider, model, usage, "
            "retrieval, trace, latency_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (chat_id, "assistant", reply.text, spec, reply_to, llm.provider, llm.model,
             json.dumps(reply.usage),
             json.dumps({"tokens": reply.retrieval.tokens, "items": reply.retrieval.items}),
             json.dumps(reply.trace, default=str), latency_ms))
        return _row(self.db.query_one("SELECT * FROM messages WHERE id=?", (cur.lastrowid,)))

    def _save_error(self, chat_id, reply_to, spec, llm, err: str) -> dict:
        cur = self.db.execute(
            "INSERT INTO messages(chat_id, role, content, engine, reply_to, provider, model, error) "
            "VALUES (?,?,?,?,?,?,?,?)", (chat_id, "assistant", "", spec, reply_to, llm.provider,
                                         llm.model, err[:500]))
        return _row(self.db.query_one("SELECT * FROM messages WHERE id=?", (cur.lastrowid,)))

    # ---------------------------------------------------------- memory write
    def _log_write(self, chat: dict, session_id: str, engine: str, status: str, events: list) -> None:
        self.db.execute(
            "INSERT INTO write_logs(profile_id, chat_id, session_id, engine, status, events) "
            "VALUES (?,?,?,?,?,?)",
            (chat["profile_id"], chat["id"], session_id, engine, status,
             json.dumps(events, default=str)))

    def write_logs(self, user: dict, profile_id: str | None = None, limit: int = 20) -> list[dict]:
        pid = self._profile_for(user, profile_id)
        rows = self.db.query_all(
            "SELECT w.*, c.title AS chat_title FROM write_logs w LEFT JOIN chats c ON c.id=w.chat_id "
            "WHERE w.profile_id=? ORDER BY w.id DESC LIMIT ?",
            (pid, max(1, min(limit, 100))))
        out = []
        for r in rows:
            d = dict(r)
            d["events"] = json.loads(d["events"])
            out.append(d)
        return out

    def stats(self, user: dict, profile_id: str | None = None) -> dict:
        """Per-engine efficiency over all replies in a profile (Inspector 'Stats' tab)."""
        pid = self._profile_for(user, profile_id)
        rows = self.db.query_all(
            "SELECT m.engine, m.usage, m.retrieval, m.latency_ms FROM messages m "
            "JOIN chats c ON c.id=m.chat_id WHERE c.profile_id=? AND m.role='assistant' "
            "AND m.error IS NULL AND m.usage IS NOT NULL", (pid,))
        agg: dict[str, dict] = {}
        for r in rows:
            u = json.loads(r["usage"] or "{}")
            ret = json.loads(r["retrieval"] or "{}")
            a = agg.setdefault(r["engine"], {
                "replies": 0, "memory_tokens": 0, "llm_calls": 0,
                "cached_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0,
            })
            a["replies"] += 1
            a["memory_tokens"] += int(ret.get("tokens") or 0)
            a["llm_calls"] += int(u.get("total_calls") or 0)
            a["cached_calls"] += int(u.get("cached_calls") or 0)
            a["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            a["completion_tokens"] += int(u.get("completion_tokens") or 0)
            a["latency_ms"] += int(r["latency_ms"] or 0)
        engines = []
        for eng, a in sorted(agg.items()):
            n = a["replies"]
            engines.append({
                "engine": eng, "replies": n,
                "avg_memory_tokens": round(a["memory_tokens"] / n, 1),
                "avg_llm_calls": round(a["llm_calls"] / n, 2),
                "avg_prompt_tokens": round(a["prompt_tokens"] / n, 1),
                "avg_latency_ms": round(a["latency_ms"] / n),
                "cached_share": round(a["cached_calls"] / a["llm_calls"], 3) if a["llm_calls"] else 0.0,
                "total_prompt_tokens": a["prompt_tokens"],
                "total_completion_tokens": a["completion_tokens"],
            })
        return {"profile": pid, "engines": engines}

    def write_chat(self, chat_id: int, sink: Callable[[dict], None] | None = None) -> dict:
        """Write the chat's messages added since its last write as one new memory session
        (for each engine of its profile). Safe to call concurrently for the same chat."""
        with self._chat_lock(chat_id):
            chat = self.db.query_one("SELECT * FROM chats WHERE id=?", (chat_id,))
            if chat is None:
                return {"status": "missing"}
            specs = [LIVE_ENGINE] if chat["mode"] == "live" else LAB_WRITE_ENGINES
            probe, last_id = self._turns(chat_id, LIVE_ENGINE, chat["written_upto_id"])
            if not probe:
                self.db.execute("UPDATE chats SET write_status='idle' WHERE id=?", (chat_id,))
                return {"status": "nothing_to_write"}
            self.db.execute("UPDATE chats SET write_status='writing' WHERE id=?", (chat_id,))
            session_id = f"c{chat_id}.s{chat['session_count'] + 1}"
            summary: dict = {"session_id": session_id, "nodes": [], "rsum_updated": False}
            incomplete_reasons: list[str] = []
            pending_states: list[tuple[str, dict]] = []
            try:
                llm = self.registry.get(chat["provider"], chat["model"])
                for spec in specs:
                    turns, _ = self._turns(chat_id, spec, chat["written_upto_id"])
                    eng = self._engine(chat["profile_id"], spec, llm, chat_id)
                    trace = Trace(sink=(lambda ev, sp=spec: sink({"engine": sp, **ev})) if sink else None)
                    try:
                        for part in chunk_session(Session(turns, session_id), self.s.write_chunk_tokens):
                            eng.write(part, trace)
                    except Exception:
                        self._log_write(chat, session_id, spec, "error", trace.events)
                        raise
                    spec_err = False
                    if spec == LIVE_ENGINE:
                        for ev in trace.of_type("facts_extracted"):
                            if not ev.get("parse_ok", True):
                                spec_err = True
                                incomplete_reasons.append(
                                    "fact extraction failed (invalid JSON or provider error)"
                                )
                        for ev in trace.of_type("node_skipped"):
                            if ev.get("reason") != "empty update":
                                spec_err = True
                                incomplete_reasons.append(
                                    f"skipped {ev.get('category', 'category')}: {ev.get('reason', 'error')}"
                                )
                        summary["nodes"] += [e["node_id"] for e in trace.of_type("node_created")]
                    else:
                        pending_states.append((spec, eng.get_state()))
                    self._log_write(chat, session_id, spec, "error" if spec_err else "done", trace.events)
            except Exception as e:  # noqa: BLE001 - recorded on the chat for the UI
                daily = getattr(e, "daily", False)
                summary = {"session_id": session_id, "error": str(e)[:300], "daily": daily}
                self.db.execute("UPDATE chats SET write_status='error', last_write=? WHERE id=?",
                                (json.dumps(summary | {"at": time.time()}), chat_id))
                return {"status": "error", **summary}
            if incomplete_reasons:
                # Never advance written_upto_id past a failed P_cat / P_m step so the
                # user's messages can be retried instead of being silently lost.
                summary.update({
                    "error": "; ".join(incomplete_reasons)[:300],
                    "incomplete": incomplete_reasons,
                    "partial": bool(summary["nodes"]),
                    "daily": False,
                    "at": time.time(),
                })
                self.db.execute("UPDATE chats SET write_status='error', last_write=? WHERE id=?",
                                (json.dumps(summary), chat_id))
                return {"status": "error", **summary}
            for spec, state in pending_states:
                MemoryStore(self.db, chat["profile_id"]).save_engine_state(spec, state)
                summary["rsum_updated"] = True
            summary["at"] = time.time()
            self.db.execute(
                "UPDATE chats SET written_upto_id=?, session_count=session_count+1, "
                "write_status='done', last_write=? WHERE id=?",
                (last_id, json.dumps(summary), chat_id))
            return {"status": "done", **summary}

    def queue_write(self, chat_id: int) -> None:
        self.db.execute("UPDATE chats SET write_status='queued' WHERE id=?", (chat_id,))
        if self.inline_writes:
            self.write_chat(chat_id)
        else:
            self._pool.submit(self.write_chat, chat_id)

    def queue_unwritten(self, user: dict, exclude: int | None = None) -> list[int]:
        """Live auto-write: queue every other live chat that has unwritten messages."""
        rows = self.db.query_all(
            "SELECT c.id FROM chats c WHERE c.user_id=? AND c.mode='live' AND c.id != ? "
            "AND c.write_status NOT IN ('queued', 'writing') "
            "AND EXISTS (SELECT 1 FROM messages m WHERE m.chat_id=c.id AND m.id > c.written_upto_id)",
            (user["id"], exclude or -1))
        for r in rows:
            self.queue_write(r["id"])
        return [r["id"] for r in rows]

    def sweep_idle(self) -> list[int]:
        """Queue live chats idle for `live_idle_minutes` that still have unwritten messages."""
        rows = self.db.query_all(
            "SELECT c.id FROM chats c WHERE c.mode='live' AND c.write_status NOT IN ('queued','writing') "
            "AND c.updated_at < datetime('now', ?) "
            "AND EXISTS (SELECT 1 FROM messages m WHERE m.chat_id=c.id AND m.id > c.written_upto_id)",
            (f"-{self.s.live_idle_minutes} minutes",))
        for r in rows:
            self.queue_write(r["id"])
        return [r["id"] for r in rows]

    def end_session(self, user: dict, chat_id: int, replay: bool = False) -> Iterator[dict]:
        """Lab 'End session' / Live 'Save to memory now': write now, streaming the trace."""
        chat = self.get_chat(user, chat_id)
        events: queue.Queue = queue.Queue()
        result: dict = {}

        def run():
            try:
                with replay_only(replay):
                    result.update(self.write_chat(chat_id, sink=lambda ev: events.put(ev)))
            finally:
                events.put(None)

        threading.Thread(target=run, daemon=True).start()
        while (ev := events.get()) is not None:
            yield {"event": "trace", "data": ev}
        if chat["mode"] == "lab" and result.get("status") in ("done", "nothing_to_write"):
            self.db.execute("UPDATE chats SET ended=1 WHERE id=?", (chat_id,))
        yield {"event": "write_done", "data": result}

    # ---------------------------------------------------------------- memory
    def _profile_for(self, user: dict, profile_id: str | None) -> str:
        if not profile_id or profile_id == "live":
            return live_profile_id(user["id"])
        self._check_profile(user, profile_id, "lab")
        return profile_id

    def memory(self, user: dict, profile_id: str | None = None) -> dict:
        pid = self._profile_for(user, profile_id)
        st = MemoryStore(self.db, pid)
        data = st.export()
        data["rsum"] = st.load_engine_state("rsum")
        data["node_count"] = st.node_count()
        return data

    def delete_memory(self, user: dict, profile_id: str | None = None) -> None:
        """Delete a profile's stored memory and judge logs. Shared `llm_cache` /
        `embed_cache` rows are kept locally for quota efficiency and reproducibility."""
        pid = self._profile_for(user, profile_id)
        MemoryStore(self.db, pid).delete_all()
        self.db.execute("DELETE FROM write_logs WHERE profile_id=?", (pid,))
        # chats already seen are treated as written, so deleted memory is not re-learned
        self.db.execute(
            "UPDATE chats SET written_upto_id=COALESCE((SELECT MAX(id) FROM messages m "
            "WHERE m.chat_id=chats.id), 0), write_status='idle', last_write=NULL WHERE profile_id=?",
            (pid,))

    def export(self, user: dict) -> dict:
        chats = []
        for c in self.db.query_all("SELECT * FROM chats WHERE user_id=? ORDER BY id", (user["id"],)):
            chats.append(_row(c) | {"messages": [
                {k: v for k, v in _row(m).items() if k not in ("trace",)}
                for m in self.db.query_all("SELECT * FROM messages WHERE chat_id=? ORDER BY id",
                                           (c["id"],))]})
        return {"user": {"id": user["id"], "username": user["username"]},
                "live_memory": self.memory(user), "chats": chats}

    # --------------------------------------------------------------- presets
    def load_preset(self, user: dict, preset_id: str, provider: str | None = None,
                    model: str | None = None, replay: bool = False) -> Iterator[dict]:
        """Lab: new sandbox profile with the preset's sessions written to Rsum and
        ChainRsum, plus an empty chat for the next session (e.g. questions A/B/C)."""
        preset = get_preset(preset_id)
        if preset is None:
            raise NotFound("preset not found")
        llm = self.registry.get(provider, model)
        prof = self.create_lab_profile(user, preset["title"])
        for sess in preset["sessions"]:
            chat = self.create_chat(user, "lab", prof["id"],
                                    title=f"Session {sess.session_id} · {preset['title']}")
            self.db.execute("UPDATE chats SET provider=?, model=? WHERE id=?",
                            (llm.provider, llm.model, chat["id"]))
            last_user = None
            for t in sess.turns:
                cur = self.db.execute(
                    "INSERT INTO messages(chat_id, role, content, engine, reply_to) VALUES (?,?,?,?,?)",
                    (chat["id"], t.speaker, t.text, None if t.speaker == USER else PRESET_ENGINE,
                     None if t.speaker == USER else last_user))
                if t.speaker == USER:
                    last_user = cur.lastrowid
            yield {"event": "session_loaded", "data": {"chat_id": chat["id"], "title": chat["title"]}}
            yield from self.end_session(user, chat["id"], replay=replay)
        nxt = self.create_chat(user, "lab", prof["id"],
                               title=f"Session {len(preset['sessions']) + 1} · {preset['title']}")
        self.db.execute("UPDATE chats SET provider=?, model=?, engine='compare' WHERE id=?",
                        (llm.provider, llm.model, nxt["id"]))
        yield {"event": "preset_ready", "data": {"profile": prof, "chat_id": nxt["id"],
                                                 "questions": preset["questions"]}}

    def import_live_to_lab(
        self,
        user: dict,
        chat_ids: list[int] | None = None,
        profile_id: str | None = None,
        name: str | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> Iterator[dict]:
        """Copy selected (or all) non-empty Live chats into a Lab sandbox profile and
        write each chat as a session to both Rsum and ChainRsum. Never alters Live."""
        llm = self.registry.get(provider, model)
        live_rows = self.db.query_all(
            "SELECT * FROM chats WHERE user_id=? AND mode='live' ORDER BY id", (user["id"],))
        by_id = {r["id"]: r for r in live_rows}
        if chat_ids:
            wanted = []
            seen: set[int] = set()
            for cid in chat_ids:
                if cid not in by_id:
                    raise NotFound(f"live chat {cid} not found")
                if cid not in seen:
                    seen.add(cid)
                    wanted.append(by_id[cid])
            # Preserve chronological order so session versions match real conversation order.
            wanted.sort(key=lambda r: r["id"])
        else:
            wanted = list(live_rows)

        to_import = []
        for c in wanted:
            turns, _ = self._turns(c["id"], LIVE_ENGINE)
            if turns:
                to_import.append((c, turns))
        if not to_import:
            raise BadRequest("No live chats with messages to import.")

        if profile_id:
            self._check_profile(user, profile_id, "lab")
            row = self.db.query_one("SELECT id, name, created_at FROM profiles WHERE id=?", (profile_id,))
            prof = dict(row)
        else:
            n = len(to_import)
            label = (name or "").strip()[:60] or f"Live import ({n} chat{'s' if n != 1 else ''})"
            prof = self.create_lab_profile(user, label)

        for c, turns in to_import:
            lab_chat = self.create_chat(user, "lab", prof["id"], title=f"Live · {c['title']}")
            self.db.execute("UPDATE chats SET provider=?, model=? WHERE id=?",
                            (llm.provider, llm.model, lab_chat["id"]))
            last_user = None
            for t in turns:
                cur = self.db.execute(
                    "INSERT INTO messages(chat_id, role, content, engine, reply_to) VALUES (?,?,?,?,?)",
                    (lab_chat["id"], t.speaker, t.text, None if t.speaker == USER else PRESET_ENGINE,
                     None if t.speaker == USER else last_user))
                if t.speaker == USER:
                    last_user = cur.lastrowid
            yield {"event": "session_loaded", "data": {"chat_id": lab_chat["id"], "title": lab_chat["title"]}}
            yield from self.end_session(user, lab_chat["id"])

        nxt = self.create_chat(user, "lab", prof["id"], title=f"Test · {prof['name']}")
        self.db.execute("UPDATE chats SET provider=?, model=?, engine='compare' WHERE id=?",
                        (llm.provider, llm.model, nxt["id"]))
        yield {"event": "import_ready", "data": {"profile": prof, "chat_id": nxt["id"],
                                                  "imported_chats": len(to_import)}}
