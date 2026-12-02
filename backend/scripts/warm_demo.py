"""Warm the response cache for the Lab demo presets (and check that they work).

Runs exactly what the UI does: a temporary user loads each preset (writes its
sessions to Rsum and ChainRsum), then asks the preset's questions in Compare mode in
order, in one chat. Afterwards the user, its chats and its memory are deleted; only
the LLM/embedding cache entries stay. On the demo day, load the same preset with the
**Cached replay** toggle on and ask the same questions in the same order: every call
is then served from the cache (no quota, no network, identical answers).

    python -m scripts.warm_demo                         # all available presets
    python -m scripts.warm_demo --presets health_work   # one preset
    python -m scripts.warm_demo --check                 # replay only: verify everything is cached

Spends free-tier quota on the first run (~25-60 LLM calls per preset); reruns are free.
"""
from __future__ import annotations

import argparse
import sys
import textwrap
import time
import uuid

from app.config import get_settings
from app.db import get_db
from app.services import auth
from app.services.appdb import live_profile_id
from app.services.chats import ChatService
from app.services.models import ModelRegistry
from app.llm.factory import make_embedder
from app.presets import list_presets

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


def wrap(s: str, indent: str) -> str:
    return textwrap.indent(textwrap.fill(s.replace("\n", " "), 100), indent)


def warm_preset(svc: ChatService, user: dict, preset: dict, replay: bool, provider, model) -> list[str]:
    problems: list[str] = []
    print(f"\n{'=' * 100}\nPRESET {preset['id']}: {preset['title']} ({preset['sessions']} sessions)")
    t0 = time.perf_counter()
    chat_id = None
    for ev in svc.load_preset(user, preset["id"], provider, model, replay=replay):
        e, d = ev["event"], ev["data"]
        if e == "session_loaded":
            print(f"  loaded {d['title']}")
        elif e == "write_done" and d.get("status") == "error":
            problems.append(f"{preset['id']}: write failed: {d}")
            print(f"  ! write error: {str(d)[:300]}")
        elif e == "preset_ready":
            chat_id = d["chat_id"]
    print(f"  sessions written in {time.perf_counter() - t0:.1f}s")
    if chat_id is None:
        return problems + [f"{preset['id']}: preset did not finish"]

    mem = svc.memory(user, svc.get_chat(user, chat_id)["profile_id"])
    names = [c["name"] + ("" if c.get("status", "active") == "active" else f" [{c['status']}]")
             for c in mem.get("categories", [])]
    print(f"  ChainRsum topics ({mem.get('node_count', 0)} nodes): {', '.join(names) or 'none'}")

    for q in preset["questions"]:
        print(f"\n  [{q['id']}] {q['text']}\n      expect: {q['expect']}")
        replies: dict[str, dict] = {}
        for ev in svc.send(user, chat_id, q["text"], provider, model, engine="compare", replay=replay):
            e, d = ev["event"], ev["data"]
            if e == "reply":
                replies[d["engine"]] = d["message"]
            elif e == "error":
                problems.append(f"{preset['id']} {q['id']} {d['engine']}: {d['message']}")
                print(f"      ! {d['engine']}: {d['message']}")
                if d.get("daily"):
                    raise SystemExit("daily quota reached; rerun tomorrow (finished presets stay cached)")
        for eng in sorted(replies):
            m = replies[eng]
            ret = m.get("retrieval") or {}
            used = f" | memory ~{ret.get('tokens', 0)} tokens"
            if eng.startswith("chainrsum"):
                tr = m.get("trace") or []
                sel = next((e.get("categories") for e in tr if e.get("type") == "categories_selected"), None)
                stop = next((e.get("reason") for e in tr if e.get("type") == "stop_reason"), None)
                used += (f": {', '.join(str(i.get('node_id')) for i in ret.get('items', []))}"
                         f" | selected {sel} | stop {stop}")
            print(f"      {eng}{used}")
            print(wrap(m["content"], "        > "))
    return problems


def delete_user(svc: ChatService, db, user: dict) -> None:
    for prof in svc.lab_profiles(user):
        svc.delete_lab_profile(user, prof["id"])
    svc._store(live_profile_id(user["id"])).delete_all()
    db.execute("DELETE FROM users WHERE id=?", (user["id"],))  # cascades: profiles, chats, messages, logs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", help="comma-separated ids (default: all available)")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--check", action="store_true", help="Cached replay only: fail on any cache miss")
    ap.add_argument("--keep", action="store_true",
                    help="keep the temporary user (prints its name) to inspect chains/traces in the app")
    ap.add_argument("--delete-user", metavar="NAME", help="delete a warmup-* user kept with --keep")
    a = ap.parse_args()

    settings, db = get_settings(), get_db()
    registry = ModelRegistry(settings, db)
    svc = ChatService(settings, db, registry, lambda: make_embedder(settings=settings, db=db),
                      inline_writes=True)
    if a.delete_user:
        row = db.query_one("SELECT id, username FROM users WHERE username=?", (a.delete_user,))
        if row is None or not row["username"].startswith("warmup-"):
            raise SystemExit("only warmup-* users created by this script can be deleted here")
        delete_user(svc, db, dict(row))
        print(f"deleted {row['username']}")
        return 0
    available = {p["id"]: p for p in list_presets() if p["available"]}
    wanted = a.presets.split(",") if a.presets else list(available)
    missing = [p for p in wanted if p not in available]
    if missing:
        raise SystemExit(f"unknown or unavailable presets: {missing} (available: {list(available)})")

    password = uuid.uuid4().hex
    user = auth.register(db, f"warmup-{uuid.uuid4().hex[:8]}", password)
    problems: list[str] = []
    try:
        for pid in wanted:
            problems += warm_preset(svc, user, available[pid], a.check, a.provider, a.model)
    finally:
        if a.keep:
            print(f"\nkept user {user['username']} (password {password}); log in to inspect, "
                  "then delete it with scripts.warm_demo --delete-user NAME")
        else:
            delete_user(svc, db, user)

    print("\n" + "=" * 100)
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        return 1
    print("all presets OK" + (" (fully cached)" if a.check else " - cache warmed; demo with Cached replay on"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
