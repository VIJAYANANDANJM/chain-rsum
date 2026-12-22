"""Web API (Phase 4a) end to end with a fake model and embedder. No network."""
from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.dialogue import ASSISTANT, USER, Session, Turn, chunk_session, trim_context
from app.llm.base import ChatResult, LLMError
from app.llm.cache import CachedLLM
from app.main import create_app
from app.services.models import ModelRegistry
from tests.test_write_path import KeywordEmbed

WORK = ("job", "work", "bank", "analyst", "manager", "promot", "career")
HEALTH = ("meat", "vegetarian", "cook", "eat", "food", "run", "weight", "diet")


def _cat(text: str) -> str | None:
    low = text.lower()
    if any(k in low for k in WORK):
        return "Work"
    if any(k in low for k in HEALTH):
        return "Health"
    return None


class SmartFake:
    """Answers every prompt type of the system with simple deterministic rules."""
    provider, model = "fake", "fake-1"

    def __init__(self, fail_daily: bool = False):
        self.fail_daily = fail_daily
        self.kinds: list[str] = []

    def list_models(self):
        return [self.model]

    def _answer(self, p: str) -> tuple[str, str]:
        if "AI memory manager" in p:
            session = p.split("[Session]", 1)[1].split("\nOutput:", 1)[0]
            facts = [{"category": c, "speaker": "user", "fact": line.strip()}
                     for line in re.findall(r"User: (.+)", session) if (c := _cat(line))]
            return "P_cat", json.dumps({"facts": facts})
        if "ONE category:" in p:
            prev = re.search(r"\[Previous Memory\] (.*)\n\[New Facts\]", p, re.S).group(1)
            facts = re.findall(r"- \((?:user|bot)\) (.+)", p)
            base = "" if prev == "none" else prev.rstrip(".") + ". "
            return "P_m", base + ". ".join(f.rstrip(".") for f in facts) + "."
        if "keep track of key personality" in p:
            return "rsum_memory", "RSUM MEMORY: " + " | ".join(re.findall(r"User: (.+)", p))[:300]
        if "list the categories that contain" in p:
            names = re.findall(r"^- ([^:]+):", p, re.M)
            q = p.split("[User message]", 1)[1]
            c = _cat(q)
            return "P_sel", json.dumps([c] if c in names else [])
        if "can you fully answer" in p:
            return "P_suf", json.dumps({"sufficient": True, "missing": ""})
        if "candidate memory node" in p:
            return "P_nbr", json.dumps({"add": False, "reason": "no"})
        q = re.findall(r"(?:User query\]|User:) (.+)", p)
        return "reply", f"Assistant: Reply to: {q[-1] if q else '?'}"

    def chat(self, messages, temperature=0.0, json_mode=False, max_tokens=None):
        kind, text = self._answer(messages[-1]["content"])
        self.kinds.append(kind)
        return ChatResult(text=text, provider=self.provider, model=self.model,
                          prompt_tokens=10, completion_tokens=5)

    def chat_stream(self, messages, temperature=0.0, max_tokens=None):
        if self.fail_daily:
            raise LLMError("daily quota exhausted: tokens per day (TPD)", status=429, daily=True)
        kind, text = self._answer(messages[-1]["content"])
        self.kinds.append(kind)
        for i in range(0, len(text), 8):
            yield text[i:i + 8]
        yield ChatResult(text=text, provider=self.provider, model=self.model,
                         prompt_tokens=10, completion_tokens=5)


class FakeRegistry(ModelRegistry):
    def __init__(self, settings, db, fake):
        super().__init__(settings, db)
        self.llm = CachedLLM(fake, db=None)

    def providers(self):
        return ["fake"]

    def models(self, provider, refresh=False):
        return ["fake-1"], None

    def get(self, provider, model):
        if model not in (None, "fake-1"):
            raise ValueError(f"model {model!r} is not offered by fake")
        return self.llm


def make_client(tmp_path, fake=None):
    s = Settings(_env_file=None, data_dir=tmp_path, llm_provider="fake", llm_model="fake-1",
                 groq_api_key="", google_api_key="")
    db = Database(tmp_path / "app.db")
    fake = fake or SmartFake()
    app = create_app(settings=s, db=db, registry=FakeRegistry(s, db, fake),
                     embedder_factory=KeywordEmbed, inline_writes=True, sweep=False)
    return TestClient(app), app, fake


def events(resp) -> list[tuple[str, dict]]:
    out = []
    for block in resp.text.strip().split("\n\n"):
        ev = re.search(r"event: (.+)", block).group(1)
        out.append((ev, json.loads(re.search(r"data: (.+)", block, re.S).group(1))))
    return out


def signup(c, name="alice", pw="correct-horse"):
    r = c.post("/api/auth/register", json={"username": name, "password": pw})
    assert r.status_code == 200, r.text
    return r.json()


def send(c, chat_id, text, **kw):
    r = c.post(f"/api/chats/{chat_id}/messages", json={"content": text, **kw})
    assert r.status_code == 200, r.text
    return events(r)


@pytest.fixture
def client(tmp_path):
    c, app, fake = make_client(tmp_path)
    signup(c)
    return c, app, fake


# -------------------------------------------------------------------- auth
def test_auth_flow(tmp_path):
    c, _, _ = make_client(tmp_path)
    assert c.get("/api/chats").status_code == 401
    u = signup(c)
    assert c.get("/api/auth/me").json()["username"] == "alice" and u["id"]
    assert "chainrsum_session" in c.cookies
    assert c.post("/api/auth/register", json={"username": "Alice", "password": "another-pass"}).status_code == 400
    assert c.post("/api/auth/register", json={"username": "bob", "password": "short"}).status_code == 400
    c.post("/api/auth/logout")
    assert c.get("/api/auth/me").json() is None
    assert c.get("/api/chats").status_code == 401
    assert c.post("/api/auth/login", json={"username": "alice", "password": "wrong-pass"}).status_code == 401
    assert c.post("/api/auth/login", json={"username": "alice", "password": "correct-horse"}).status_code == 200
    assert c.get("/api/auth/me").json()["username"] == "alice"


def test_users_cannot_see_each_others_chats(tmp_path):
    c, app, _ = make_client(tmp_path)
    signup(c, "alice")
    chat = c.post("/api/chats", json={"mode": "live"}).json()
    c.post("/api/auth/logout")
    signup(c, "bobby")
    assert c.get(f"/api/chats/{chat['id']}/messages").status_code == 404
    assert c.get("/api/chats?mode=live").json() == []


# -------------------------------------------------------------------- live
def test_live_reply_streams_tokens_trace_and_persists(client):
    c, _, fake = client
    chat = c.post("/api/chats", json={"mode": "live"}).json()
    evs = send(c, chat["id"], "Hi there, how are you?")
    kinds = [e for e, _ in evs]
    assert kinds[0] == "user_message" and kinds[-1] == "done"
    assert kinds.count("token") >= 2 and "trace" in kinds and "reply" in kinds
    reply = next(d for e, d in evs if e == "reply")["message"]
    assert reply["content"] == "Reply to: Hi there, how are you?" and reply["engine"] == "chainrsum"
    assert "".join(d["text"] for e, d in evs if e == "token") == reply["content"]
    msgs = c.get(f"/api/chats/{chat['id']}/messages").json()
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert c.get("/api/chats?mode=live").json()[0]["title"] == "Hi there, how are you?"


def test_live_memory_carries_across_chats_via_auto_write(client):
    c, _, _ = client
    c1 = c.post("/api/chats", json={"mode": "live"}).json()
    send(c, c1["id"], "I work as an analyst at a bank.")
    assert c.get("/api/memory").json()["node_count"] == 0       # not written yet
    c2 = c.post("/api/chats", json={"mode": "live"}).json()      # new chat -> write chat 1
    mem = c.get("/api/memory").json()
    assert [n["node_id"] for n in mem["chains"]["Work"]] == ["Work#1"]
    first = {x["id"]: x for x in c.get("/api/chats?mode=live").json()}[c1["id"]]
    assert first["write_status"] == "done" and first["last_write"]["nodes"] == ["Work#1"]
    assert first["unwritten"] == 0

    evs = send(c, c2["id"], "What is my job?")
    reply = next(d for e, d in evs if e == "reply")["message"]
    assert [i["node_id"] for i in reply["retrieval"]["items"]] == ["Work#1"]
    assert any(e == "trace" and d["type"] == "anchor" for e, d in evs)


def test_switching_chats_writes_the_others(client):
    c, _, _ = client
    c1 = c.post("/api/chats", json={"mode": "live"}).json()
    c2 = c.post("/api/chats", json={"mode": "live"}).json()
    send(c, c2["id"], "I eat meat every day.")
    c.post(f"/api/chats/{c1['id']}/open")
    assert "Health" in c.get("/api/memory").json()["chains"]


def test_live_save_now_and_rewrite_only_new_messages(client):
    c, _, _ = client
    chat = c.post("/api/chats", json={"mode": "live"}).json()
    send(c, chat["id"], "I work at a bank as an analyst.")
    done = events(c.post(f"/api/chats/{chat['id']}/end"))[-1]
    assert done[0] == "write_done" and done[1]["nodes"] == ["Work#1"]
    assert events(c.post(f"/api/chats/{chat['id']}/end"))[-1][1]["status"] == "nothing_to_write"
    send(c, chat["id"], "I got promoted to manager.")
    done = events(c.post(f"/api/chats/{chat['id']}/end"))[-1][1]
    assert done["nodes"] == ["Work#2"] and done["session_id"].endswith(".s2")
    chain = c.get("/api/memory").json()["chains"]["Work"]
    assert "promoted" in chain[1]["text"] and "promoted" not in chain[0]["text"]
    assert all(n["created_at"] for n in chain)  # shown as "Saved …" on the My memory page


def test_idle_sweep_writes_inactive_chats(client):
    c, app, _ = client
    chat = c.post("/api/chats", json={"mode": "live"}).json()
    send(c, chat["id"], "I started running.")
    assert app.state.chats.sweep_idle() == []                    # not idle yet
    app.state.db.execute("UPDATE chats SET updated_at=datetime('now','-31 minutes') WHERE id=?",
                         (chat["id"],))
    assert app.state.chats.sweep_idle() == [chat["id"]]
    assert "Health" in c.get("/api/memory").json()["chains"]


def test_daily_quota_error_is_reported_and_model_flagged(tmp_path):
    c, app, _ = make_client(tmp_path, SmartFake(fail_daily=True))
    signup(c)
    chat = c.post("/api/chats", json={"mode": "live"}).json()
    evs = send(c, chat["id"], "hello")
    err = next(d for e, d in evs if e == "error")
    assert err["daily"] is True and err["model_status"] == "quota"
    cat = c.get("/api/models").json()
    assert cat["providers"][0]["models"][0]["status"] == "quota"
    msgs = c.get(f"/api/chats/{chat['id']}/messages").json()
    assert msgs[-1]["error"] and msgs[-1]["role"] == "assistant"


def test_bad_requests(client):
    c, _, _ = client
    assert c.post("/api/chats/999/messages", json={"content": "x"}).status_code == 404
    chat = c.post("/api/chats", json={"mode": "live"}).json()
    assert c.post(f"/api/chats/{chat['id']}/messages",
                  json={"content": "x", "model": "nope"}).status_code == 400
    assert c.post("/api/chats", json={"mode": "lab"}).status_code == 400  # needs a profile


def test_rename_search_delete_and_export(client):
    c, _, _ = client
    chat = c.post("/api/chats", json={"mode": "live"}).json()
    send(c, chat["id"], "I adore pottery.")
    assert c.patch(f"/api/chats/{chat['id']}", json={"title": "Pottery"}).json()["title"] == "Pottery"
    assert len(c.get("/api/chats?mode=live&q=pottery").json()) == 1
    assert c.get("/api/chats?mode=live&q=zebra").json() == []
    exp = c.get("/api/export").json()
    assert exp["chats"][0]["messages"][0]["content"] == "I adore pottery."
    c.delete(f"/api/chats/{chat['id']}")
    assert c.get("/api/chats?mode=live").json() == []


def test_delete_my_memory(client):
    c, app, _ = client
    chat = c.post("/api/chats", json={"mode": "live"}).json()
    send(c, chat["id"], "I work at a bank.")
    c.post(f"/api/chats/{chat['id']}/end")
    assert c.get("/api/memory").json()["node_count"] == 1
    c.delete("/api/memory")
    assert c.get("/api/memory").json()["node_count"] == 0
    assert c.get("/api/chats?mode=live").json()[0]["unwritten"] == 0  # not re-learned
    assert app.state.db.query_one("SELECT COUNT(*) n FROM judge_log WHERE profile LIKE 'live:%'")["n"] == 0


# --------------------------------------------------------------------- lab
def test_lab_compare_and_end_session_write_both_engines(client):
    c, _, _ = client
    prof = c.post("/api/lab/profiles", json={"name": "Test"}).json()
    chat = c.post("/api/chats", json={"mode": "lab", "profile_id": prof["id"]}).json()
    evs = send(c, chat["id"], "I work as an analyst at a bank.", engine="compare")
    replies = {d["engine"]: d["message"] for e, d in evs if e == "reply"}
    assert set(replies) == {"rsum", "chainrsum"}
    assert {d["engine"] for e, d in evs if e == "token"} == {"rsum", "chainrsum"}
    evs = events(c.post(f"/api/chats/{chat['id']}/end"))
    assert {d.get("engine") for e, d in evs if e == "trace"} == {"rsum", "chainrsum"}
    assert evs[-1][1]["rsum_updated"] is True and evs[-1][1]["nodes"] == ["Work#1"]
    mem = c.get(f"/api/memory?profile_id={prof['id']}").json()
    assert mem["rsum"]["memory"].startswith("RSUM MEMORY") and "Work" in mem["chains"]
    assert c.get("/api/memory").json()["node_count"] == 0      # Live memory untouched
    assert c.get(f"/api/chats?mode=lab&profile_id={prof['id']}").json()[0]["ended"] == 1


def test_lab_variant_engine(client):
    c, _, _ = client
    prof = c.post("/api/lab/profiles", json={"name": "V"}).json()
    chat = c.post("/api/chats", json={"mode": "lab", "profile_id": prof["id"]}).json()
    evs = send(c, chat["id"], "hello", engine="chainrsum:V2")
    assert next(d for e, d in evs if e == "reply")["engine"] == "chainrsum:V2"
    assert c.post(f"/api/chats/{chat['id']}/messages",
                  json={"content": "x", "engine": "chainrsum:V99"}).status_code == 400


def test_preset_load_builds_versioned_chains_and_next_session(client):
    c, _, _ = client
    evs = events(c.post("/api/lab/presets/health_work/load", json={}))
    kinds = [e for e, _ in evs]
    assert kinds.count("session_loaded") == 2 and kinds.count("write_done") == 2
    ready = evs[-1][1]
    assert evs[-1][0] == "preset_ready" and len(ready["questions"]) == 3
    mem = c.get(f"/api/memory?profile_id={ready['profile']['id']}").json()
    assert [n["version"] for n in mem["chains"]["Work"]] == [1, 2]
    assert mem["rsum"] is not None
    chats = c.get(f"/api/chats?mode=lab&profile_id={ready['profile']['id']}").json()
    assert len(chats) == 3 and sum(ch["ended"] for ch in chats) == 2
    evs = send(c, ready["chat_id"], "What was my job before the promotion?", engine="compare")
    assert {d["engine"] for e, d in evs if e == "reply"} == {"rsum", "chainrsum"}


def test_models_endpoint(client):
    c, _, _ = client
    cat = c.get("/api/models").json()
    assert cat["default"] == {"provider": "fake", "model": "fake-1"}
    assert cat["providers"][0]["models"][0] == {"id": "fake-1", "status": "ok", "note": ""}


# ------------------------------------------------------------- size limits
def test_trim_context_and_chunk_session():
    turns = [Turn(USER if i % 2 == 0 else ASSISTANT, "x" * 400) for i in range(10)]
    t = trim_context(turns, 350)
    assert t[-1] is turns[-1] and t[0].speaker == USER and len(t) < 10
    s = Session(turns, "c1.s1")
    parts = chunk_session(s, 250)
    assert len(parts) > 1 and sum(len(p.turns) for p in parts) == 10
    assert all(p.session_id == "c1.s1" for p in parts)
    assert chunk_session(s, 10_000) == [s]


def test_import_live_chats_to_sandbox_leaves_live_untouched(client):
    c, _, _ = client
    # Empty live chats -> 400
    assert c.post("/api/lab/import-live", json={}).status_code == 400

    # Create two Live chats (leave chat1 unwritten, write chat1 via end, keep chat2 unwritten)
    chat1 = c.post("/api/chats", json={"mode": "live"}).json()["id"]
    send(c, chat1, "I work as an analyst at a bank.")
    chat2 = c.post("/api/chats", json={"mode": "live"}).json()["id"]
    send(c, chat2, "I became vegetarian last month.")

    live_chats_before = c.get("/api/chats?mode=live").json()
    live_mem_before = c.get("/api/memory").json()

    evs = events(c.post("/api/lab/import-live", json={"name": "Real test"}))
    kinds = [e for e, _ in evs]
    assert kinds.count("session_loaded") == 2 and kinds.count("write_done") == 2
    ready = evs[-1][1]
    assert evs[-1][0] == "import_ready" and ready["imported_chats"] == 2
    pid = ready["profile"]["id"]

    # Lab sandbox has both ChainRsum chains and Rsum global memory
    lab_mem = c.get(f"/api/memory?profile_id={pid}").json()
    assert "Work" in lab_mem["chains"] and "Health" in lab_mem["chains"]
    assert lab_mem["rsum"] is not None and len(lab_mem["rsum"]["history"]) == 2

    # Ready-to-compare chat answers using both engines in Lab
    cmp_evs = send(c, ready["chat_id"], "What is my job and diet?", engine="compare")
    assert {d["engine"] for e, d in cmp_evs if e == "reply"} == {"rsum", "chainrsum"}

    # Live chats and Live memory were not altered at all by the export
    assert c.get("/api/chats?mode=live").json() == live_chats_before
    assert c.get("/api/memory").json() == live_mem_before


def test_write_chat_does_not_advance_cursor_on_pcat_failure(tmp_path):
    class BadPcat(SmartFake):
        def _answer(self, p: str):
            if "AI memory manager" in p:
                return "P_cat", "not valid json at all"
            return super()._answer(p)

    c, _, _ = make_client(tmp_path, BadPcat())
    signup(c)
    chat = c.post("/api/chats", json={"mode": "live"}).json()
    send(c, chat["id"], "I work as an analyst at a bank.")
    done = events(c.post(f"/api/chats/{chat['id']}/end"))[-1][1]
    assert done["status"] == "error" and "fact extraction failed" in done["error"]
    row = c.get("/api/chats?mode=live").json()[0]
    assert row["write_status"] == "error" and row["written_upto_id"] == 0 and row["unwritten"] >= 1


def test_write_chat_does_not_advance_cursor_on_pm_skip(tmp_path):
    class BadPm(SmartFake):
        def chat(self, messages, temperature=0.0, json_mode=False, max_tokens=None):
            if "ONE category:" in messages[-1]["content"]:
                raise LLMError("HTTP 500")
            return super().chat(messages, temperature=temperature, json_mode=json_mode,
                              max_tokens=max_tokens)

    c, _, _ = make_client(tmp_path, BadPm())
    signup(c)
    chat = c.post("/api/chats", json={"mode": "live"}).json()
    send(c, chat["id"], "I work as an analyst at a bank.")
    done = events(c.post(f"/api/chats/{chat['id']}/end"))[-1][1]
    assert done["status"] == "error" and "skipped" in done["error"]
    row = c.get("/api/chats?mode=live").json()[0]
    assert row["write_status"] == "error" and row["written_upto_id"] == 0


def test_long_life_changes_preset_registered_and_loadable(client):
    c, _, _ = client
    presets = c.get("/api/lab/presets").json()
    ids = {p["id"]: p for p in presets}
    assert "health_work" in ids and "long_life_changes" in ids
    assert ids["long_life_changes"]["sessions"] == 6
    assert len(ids["long_life_changes"]["questions"]) == 5
    evs = events(c.post("/api/lab/presets/long_life_changes/load", json={}))
    kinds = [e for e, _ in evs]
    assert kinds.count("session_loaded") == 6 and kinds.count("write_done") == 6
    assert evs[-1][0] == "preset_ready"
