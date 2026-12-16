"""Fixes for the Live/Lab app: thread safety, concurrent writes, judge_log privacy."""
from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

from app.db import Database
from app.llm.cache import CachedLLM
from app.memory.models import Node
from app.memory.store import MemoryStore
from app.pipeline.writer import write_session
from app.presets import HEALTH_WORK
from tests.test_read_path import QB, JudgeLLM, VecEmbed, make_store, run
from tests.test_write_path import KeywordEmbed, ScriptedLLM, pcat


def test_memory_db_is_shared_across_threads():
    db = Database(":memory:")
    MemoryStore(db, "p").append(Node("Work", 0, 1, "analyst"))
    seen = {}
    t = threading.Thread(target=lambda: seen.setdefault("n", MemoryStore(db, "p").node_count()))
    t.start()
    t.join()
    assert seen["n"] == 1


def test_separate_memory_dbs_stay_separate():
    a, b = Database(":memory:"), Database(":memory:")
    MemoryStore(a, "p").append(Node("Work", 0, 1, "x"))
    assert MemoryStore(b, "p").node_count() == 0


def test_concurrent_appends_get_unique_contiguous_versions(tmp_path):
    st = MemoryStore(Database(tmp_path / "c.db"), "p")
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda i: st.append(Node("Work", 0, 0, f"t{i}")).version, range(40)))
    assert sorted(res) == list(range(1, 41))
    assert [n.version for n in st.chain("Work")] == list(range(1, 41))


def test_concurrent_write_sessions_on_same_profile_are_serialised(tmp_path):
    db = Database(tmp_path / "w.db")

    def one(_):
        llm = CachedLLM(ScriptedLLM([pcat(("Health", "eats meat daily"))]), db=None)
        return write_session(HEALTH_WORK["sessions"][0], MemoryStore(db, "live:u1"), llm,
                             KeywordEmbed())

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, range(4)))
    st = MemoryStore(db, "live:u1")
    assert st.category_names() == ["Health"]
    assert [n.version for n in st.chain("Health")] == [1, 2, 3, 4]


def test_judge_log_records_profile_and_delete_my_memory_removes_it(tmp_path):
    db = Database(tmp_path / "j.db")
    st = make_store(db)
    run(QB, store=st, db=db)
    other = make_store(db).__class__(db, "someone-else")
    assert db.query_one("SELECT COUNT(*) n FROM judge_log WHERE profile='p'")["n"] == 4
    db.execute("INSERT INTO judge_log(prompt_name, prompt, input_json, provider, model, parse_ok, "
               "attempts, profile) VALUES ('P_sel','x','{}','f','m',1,1,'someone-else')")
    st.delete_all()
    assert db.query_one("SELECT COUNT(*) n FROM judge_log WHERE profile='p'")["n"] == 0
    assert db.query_one("SELECT COUNT(*) n FROM judge_log WHERE profile=?",
                        (other.profile,))["n"] == 1
    assert st.node_count() == 0


def test_old_database_gets_judge_log_profile_column(tmp_path):
    path = tmp_path / "old.db"
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE judge_log (id INTEGER PRIMARY KEY, prompt_name TEXT NOT NULL, "
              "prompt TEXT NOT NULL, input_json TEXT NOT NULL, provider TEXT NOT NULL, "
              "model TEXT NOT NULL, raw_output TEXT, output_json TEXT, parse_ok INTEGER NOT NULL, "
              "attempts INTEGER NOT NULL, run_id TEXT, created_at TEXT)")
    c.commit()
    c.close()
    db = Database(path)
    cols = {r["name"] for r in db.query_all("PRAGMA table_info(judge_log)")}
    assert "profile" in cols
