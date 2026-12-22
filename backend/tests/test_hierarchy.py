"""Dynamic hierarchical categories (design update D4, Phase 4d). Offline."""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import replace

import numpy as np
import pytest

from app.db import Database
from app.dialogue import USER, Session, Turn
from app.llm.base import ChatResult
from app.llm.cache import CachedLLM
from app.memory.models import Category, Node
from app.memory.store import MemoryStore
from app.pipeline.config import FULL, variant
from app.pipeline.hierarchy import maybe_merge, resolve, validate_split
from app.pipeline.searcher import search
from app.pipeline.writer import write_session
from app.trace import Trace

TOPICS = [("diabetes", "insulin", "sugar", "medicine"), ("sleep", "night", "bed", "nap"),
          ("run", "walk", "exercise", "gym"), ("bank", "work", "job")]


class TopicEmbed:
    provider, model = "fake", "topic"

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            low = t.lower()
            v = [sum(low.count(k) for k in topic) for topic in TOPICS]
            v.append(0 if any(v) else 1)
            out.append(v)
        return np.asarray(out, dtype=np.float32)


class HierLLM:
    """P_cat / P_split from queues; P_m = previous memory + new facts, one sentence each."""
    provider, model = "fake", "hier"

    def __init__(self, pcat=(), split=()):
        self.pcat, self.split = list(pcat), list(split)
        self.kinds: list[str] = []
        self.prompts: list[str] = []

    def list_models(self):
        return [self.model]

    def chat(self, messages, temperature=0.0, json_mode=False, max_tokens=None):
        p = messages[0]["content"]
        self.prompts.append(p)
        if "has grown large" in p:
            self.kinds.append("P_split")
            return self._r(self.split.pop(0))
        if "AI memory manager" in p:
            self.kinds.append("P_cat")
            return self._r(self.pcat.pop(0))
        if "Compress the following memory" in p:
            mem = re.search(r"\[Memory\] (.*)\nOutput:", p, re.S).group(1)
            return self._r(mem.strip())
        self.kinds.append("P_m")
        prev = re.search(r"\[Previous Memory\] (.*)\n\[New Facts\]", p, re.S).group(1)
        facts = [f.rstrip(".") + "." for f in re.findall(r"- \((?:user|bot)\) (.+)", p)]
        base = [] if prev == "none" else [prev.strip()]
        return self._r(" ".join(base + facts))

    def _r(self, text):
        return ChatResult(text=text, provider=self.provider, model=self.model)


def facts(*items):
    return json.dumps({"facts": [{"category": c, "speaker": "user", "fact": f} for c, f in items]})


def split_reply(*groups):
    return json.dumps({"split": True, "subtopics": [{"name": n, "sentences": s} for n, s in groups]})


HEALTH6 = facts(("Health", "Has diabetes"), ("Health", "Takes insulin every morning"),
                ("Health", "Sleeps badly at night"), ("Health", "Takes a nap after lunch"),
                ("Health", "Goes for a walk daily"), ("Health", "Joined a gym"))
SPLIT3 = split_reply(("Diabetes", [1, 2]), ("Sleep", [3, 4]), ("Exercise", [5, 6]))
S = lambda i: Session([Turn(USER, f"session {i}")], session_id=i)  # noqa: E731


@pytest.fixture
def store():
    return MemoryStore(Database(":memory:"), "p", embed_model="topic")


def write(store, llm, i, cfg=FULL, emb=None):
    tr = Trace()
    nodes = write_session(S(i), store, CachedLLM(llm, db=None), emb or TopicEmbed(), cfg, tr)
    return nodes, tr


# ------------------------------------------------------------------ split
def test_full_category_splits_into_subtopics_from_its_own_sentences(store):
    llm = HierLLM([HEALTH6], [SPLIT3])
    emb = TopicEmbed()
    nodes, tr = write(store, llm, 1, emb=emb)
    assert llm.kinds == ["P_cat", "P_m", "P_split"]          # children need no rewrite call
    assert store.category("Health").status == "split"
    kids = [c.name for c in store.children("Health")]
    assert kids == ["Health › Diabetes", "Health › Sleep", "Health › Exercise"]
    d1 = store.get("Health › Diabetes#1")
    assert d1.text == "Has diabetes. Takes insulin every morning."
    assert d1.delta == "split from Health v1" and d1.source_refs == ["Health#1"]
    assert d1.embedding is not None and store.category("Health › Diabetes").parent == "Health"
    assert len(store.chain("Health")) == 1                    # parent history kept, not grown
    ev = tr.of_type("category_split")[0]
    assert ev["children"] == kids and ev["nodes"] == [f"{k}#1" for k in kids]
    assert [n.node_id for n in nodes] == ["Health#1"] + [f"{k}#1" for k in kids]
    assert emb.calls == 3   # new label, node text, and ONE batch for all split children


def test_new_facts_go_to_subtopics_after_a_split(store):
    llm = HierLLM([HEALTH6, facts(("Health", "Started new insulin doses"), ("Sleep", "Bought a new bed"))],
                  [SPLIT3])
    write(store, llm, 1)
    _, tr = write(store, llm, 2)
    pcat2 = [p for p in llm.prompts if "list of existing memory categories" in p][1]
    assert "- Health › Sleep:" in pcat2 and "\n- Health:" not in pcat2   # only active leaves
    got = {e["label"]: (e["assigned_to"], e["action"]) for e in tr.of_type("category_assigned")}
    assert got["Health"] == ("Health › Diabetes", "routed")              # by embedding
    assert got["Sleep"] == ("Health › Sleep", "existing")                 # by leaf name
    assert len(store.chain("Health › Diabetes")) == 2 and len(store.chain("Health")) == 1


def test_declined_split_respects_cooldown(store):
    six = lambda i: facts(*[("Health", f"walk fact {i}.{k}") for k in range(6)])  # noqa: E731
    llm = HierLLM([six(1), facts(("Health", "walked")), facts(("Health", "walked more"))],
                  [json.dumps({"split": False, "subtopics": []}), json.dumps({"split": False, "subtopics": []})])
    write(store, llm, 1)
    assert store.category("Health").status == "active" and store.category("Health").checked_version == 1
    write(store, llm, 2)                                     # v2: only 1 version since check
    assert llm.kinds.count("P_split") == 1
    write(store, llm, 3)                                     # v3: cooldown (2) passed
    assert llm.kinds.count("P_split") == 2


def test_small_categories_and_max_depth_are_not_split(store):
    llm = HierLLM([facts(("Health", "Has diabetes"), ("Health", "Sleeps badly"))])
    write(store, llm, 1)
    assert "P_split" not in llm.kinds                        # 2 sentences < K
    deep = MemoryStore(Database(":memory:"), "q")
    deep.add_category(Category("A › B › C", "x", np.ones(5, "f4")))
    llm2 = HierLLM([facts(*[("A › B › C", f"fact {k}") for k in range(6)])])
    write(deep, llm2, 1)
    assert "P_split" not in llm2.kinds                       # depth 3 = max_depth


def test_split_is_recursive(store):
    diabetes = facts(*[("Diabetes", f"insulin fact {k}") for k in range(4)])  # 2 + 4 = 6 sentences
    more = facts(("Diabetes", "sugar check before dinner"))                     # v3 = 7 sentences
    llm = HierLLM([HEALTH6, diabetes, more],
                  [SPLIT3, split_reply(("Medication", [1, 2, 3, 4]), ("Diet", [5, 6, 7]))])
    write(store, llm, 1)
    write(store, llm, 2)   # Diabetes v2 is full, but a new subtopic waits (cooldown)
    assert store.category("Health › Diabetes").status == "active"
    write(store, llm, 3)   # v3: cooldown passed -> splits again
    assert store.category("Health › Diabetes").status == "split"
    assert [c.name for c in store.children("Health › Diabetes")] == [
        "Health › Diabetes › Medication", "Health › Diabetes › Diet"]
    assert store.category("Health › Diabetes › Medication").depth == 3


def test_flat_variant_never_splits(store):
    llm = HierLLM([HEALTH6])
    write(store, llm, 1, cfg=variant("V9-FLAT"))
    assert "P_split" not in llm.kinds and store.category("Health").status == "active"


# ---------------------------------------------------------- tree reading
def test_neighbours_follow_the_tree(store):
    write(store, HierLLM([HEALTH6], [SPLIT3]), 1)
    sleep1 = store.get("Health › Sleep#1")
    assert [n.node_id for n in store.neighbors(sleep1)] == ["Health#1"]          # pre-split history
    parent_last = store.get("Health#1")
    assert {n.node_id for n in store.neighbors(parent_last)} == {
        "Health › Diabetes#1", "Health › Sleep#1", "Health › Exercise#1"}       # into subtopics


def test_reading_selects_leaves_and_expands_into_parent_history():
    from tests.test_read_path import JudgeLLM, VecEmbed, Q_VEC

    q = "How have I been sleeping?"
    Q_VEC[q] = [0, 1, 0, 0]
    st = MemoryStore(Database(":memory:"), "r")
    st.add_category(Category("Health", "x", np.asarray([1, 1, 0, 0], "f4"), status="split"))
    st.add_category(Category("Health › Sleep", "sleep", np.asarray([0, 1, 0, 0], "f4"), parent="Health"))
    st.append(Node("Health", 0, 1, "Older history: slept badly for years.", embedding=np.asarray([1, 1, 0, 0], "f4")))
    st.append(Node("Health › Sleep", 0, 2, "Sleeps well now.", embedding=np.asarray([0, 1, 0, 0], "f4")))
    judge = JudgeLLM(sel={q: ["Sleep"]}, suf=lambda qq, m: "history" in m.lower(), nbr=lambda qq, c: True)
    tr = Trace()
    res = search(q, st, CachedLLM(judge, db=None), VecEmbed(), FULL, tr)
    sel = tr.of_type("categories_selected")[0]
    assert sel["available"] == ["Health › Sleep"] and sel["categories"] == ["Health › Sleep"]
    assert res.roles["Health#1"] == "neighbour" and res.stop_reason == "sufficient"


# ------------------------------------------------------------------ merge
def test_tiny_similar_siblings_are_merged(store):
    store.add_category(Category("Health", "x", np.ones(5, "f4"), 0, status="split"))
    for n in ("Health › Walking", "Health › Walks"):
        store.add_category(Category(n, "walk", np.asarray([0, 0, 1, 0, 0], "f4"), 0, parent="Health"))
        store.append(Node(n, 0, 0, "Walks daily.", embedding=np.asarray([0, 0, 1, 0, 0], "f4")))
    tr = Trace()
    node = maybe_merge(store, "Health", CachedLLM(HierLLM(), db=None), TopicEmbed(), FULL, 5, tr)
    assert node.node_id == "Health › Walking#2" and node.embedding is not None
    assert store.category("Health › Walks").status == "merged"
    assert resolve(store, "Health › Walks") == "Health › Walking"
    assert tr.of_type("category_merged")[0]["into"] == "Health › Walking"


def test_subtopics_created_this_session_are_not_merged(store):
    store.add_category(Category("H", "x", np.ones(5, "f4"), 0, status="split"))
    for n in ("H › A", "H › B"):
        store.add_category(Category(n, "walk", np.asarray([0, 0, 1, 0, 0], "f4"), 7, parent="H"))
        store.append(Node(n, 0, 7, "Walks.", embedding=np.asarray([0, 0, 1, 0, 0], "f4")))
    assert maybe_merge(store, "H", CachedLLM(HierLLM(), db=None), TopicEmbed(), FULL, 7, Trace()) is None


# ------------------------------------------------------------- utilities
def test_validate_split():
    assert validate_split({"split": False}, 6) == {"split": False, "subtopics": []}
    one = validate_split({"split": True, "subtopics": [{"name": "A", "sentences": [1, 2]}]}, 6)
    assert one["split"] is False                                      # needs >= 2 groups
    v = validate_split({"split": True, "subtopics": [
        {"name": "A › x", "sentences": [1, 2, 99]}, {"name": "B", "sentences": [2, 3]},
        {"name": "b", "sentences": [4]}, {"name": "", "sentences": [5]}]}, 6)
    assert [g["name"] for g in v["subtopics"]] == ["A   x", "B"]       # no path separator, no dups
    assert v["subtopics"][0]["sentences"] == [1, 2, 4, 5, 6]          # leftovers -> first group
    assert v["subtopics"][1]["sentences"] == [3]
    with pytest.raises(ValueError):
        validate_split(["nope"], 6)


def test_old_database_gets_hierarchy_columns(tmp_path):
    path = tmp_path / "old.db"
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE categories (profile TEXT NOT NULL, name TEXT NOT NULL, description TEXT "
              "NOT NULL DEFAULT '', embedding BLOB, embed_model TEXT, created_session TEXT, created_at "
              "TEXT NOT NULL DEFAULT (datetime('now')), PRIMARY KEY (profile, name))")
    c.execute("INSERT INTO categories(profile, name) VALUES ('p', 'Work')")
    c.commit()
    c.close()
    st = MemoryStore(Database(path), "p")
    cat = st.category("Work")
    assert cat.status == "active" and cat.parent is None and cat.checked_version == 0


def test_flat_config_flag():
    assert FULL.hierarchy is True and variant("V9-FLAT").hierarchy is False
    assert replace(FULL, max_depth=2).max_depth == 2


def test_long_but_few_sentences_also_counts_as_full(store):
    long_facts = facts(*[("Health", "walks " + "very " * 32 + f"far {k}") for k in range(3)])  # 3 long sentences
    llm = HierLLM([long_facts], [json.dumps({"split": False, "subtopics": []})])
    write(store, llm, 1)
    assert "P_split" in llm.kinds                             # 3 sentences < K, but > 90 words
