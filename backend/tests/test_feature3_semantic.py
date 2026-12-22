"""Tests for Review 2 Feature 3: FlatRAGEngine, semantic dedupe, semantic shared_with, and P_sel safety net."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

from app.db import Database
from app.dialogue import ASSISTANT, USER, Session, Turn
from app.engines import FlatRAGEngine, ChainRsumEngine, make_engine
from app.llm.base import ChatResult
from app.llm.cache import CachedLLM
from app.memory.models import Category, Node
from app.memory.store import MemoryStore
from app.pipeline.config import FULL, ChainRsumConfig, variant
from app.pipeline.context import dedupe
from app.pipeline.searcher import search
from app.pipeline.writer import write_session
from app.trace import Trace
from eval.runner import _ranked_retrieval_ids


class SemanticStubEmbed:
    """Deterministic unit-vector embedder mapping semantic clusters cleanly."""
    provider, model = "fake", "sem-stub"

    def __init__(self, mapping: dict[str, list[float]]):
        self.mapping = mapping
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        for key, v in self.mapping.items():
            if key in low:
                return v
        return [0.0, 0.0, 0.0, 1.0]

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return np.asarray([self._vec(t) for t in texts], dtype=np.float32)


class DummyLLM:
    provider, model = "fake", "dummy"

    def __init__(self, pcat_queue=(), sel_reply="[]", suf_reply=True, nbr_reply=False):
        self.pcat_queue = list(pcat_queue)
        self.sel_reply = sel_reply
        self.suf_reply = suf_reply
        self.nbr_reply = nbr_reply
        self.prompts: list[str] = []

    def list_models(self):
        return [self.model]

    def chat(self, messages, temperature=0.0, json_mode=False, max_tokens=None, purpose=""):
        p = messages[-1]["content"]
        self.prompts.append(p)
        if "AI memory manager" in p:
            text = self.pcat_queue.pop(0) if self.pcat_queue else '{"facts": []}'
        elif "ONE category:" in p:
            facts = re.findall(r"- \((?:user|bot)\) (.+)", p)
            text = " ".join(f.rstrip(".") + "." for f in facts)
        elif "list the categories" in p:
            text = self.sel_reply
        elif "can you fully answer" in p:
            text = json.dumps({"sufficient": self.suf_reply, "missing": "" if self.suf_reply else "more"})
        elif "candidate memory node" in p:
            text = json.dumps({"add": self.nbr_reply, "reason": "ok"})
        else:
            text = "Assistant reply."
        return ChatResult(text=text, provider=self.provider, model=self.model, prompt_tokens=10, completion_tokens=5)


# --------------------------------------------------------------- FlatRAGEngine
def test_flat_rag_engine_retrieval_order_and_roundtrip():
    emb = SemanticStubEmbed({
        "bruno": [1.0, 0.0, 0.0, 0.0],
        "dog": [0.95, 0.1, 0.0, 0.0],
        "hospital": [0.0, 1.0, 0.0, 0.0],
        "cricket": [0.0, 0.0, 1.0, 0.0],
        "pet": [0.9, 0.0, 0.0, 0.0],
    })
    llm = DummyLLM()
    eng = make_engine("flat_rag:2", CachedLLM(llm, db=None), embedder=emb)
    assert isinstance(eng, FlatRAGEngine) and eng.k == 2

    s1 = Session([
        Turn(USER, "I adopted a dog named Bruno."),
        Turn(ASSISTANT, "Cute name!"),
        Turn(USER, "I work at the city hospital."),
    ], session_id=1)
    s2 = Session([
        Turn(USER, "We watched a cricket match."),
        Turn(USER, "My pet Bruno loves the park."),
    ], session_id=2)

    eng.write(s1)
    eng.write(s2)
    reply = eng.respond([Turn(USER, "What is my dog named?")])
    items = reply.retrieval.items
    assert len(items) == 2
    # Conversation order preserved in memory_text & items (session 1 then session 2)
    assert items[0]["session_id"] == 1 and "Bruno" in items[0]["text"]
    assert items[1]["session_id"] == 2 and "Bruno" in items[1]["text"]
    assert reply.usage["total_calls"] == 1

    # Retrieval ranking for Recall@K/MRR orders by score desc
    _, ranked_sids = _ranked_retrieval_ids("flat_rag:2", reply.trace, items)
    assert set(ranked_sids) == {"session:1", "session:2"}

    eng2 = make_engine("flat_rag", CachedLLM(llm, db=None), embedder=emb)
    assert eng2.k == 5
    eng2.load_state(eng.get_state())
    assert len(eng2.docs) == 5 and len(eng2.vectors) == 5

    with pytest.raises(ValueError):
        make_engine("flat_rag:0", CachedLLM(llm, db=None), embedder=emb)


# --------------------------------------------------------------- Semantic Dedupe
def test_semantic_dedupe_drops_paraphrases_while_keeping_distinct_facts():
    emb = SemanticStubEmbed({
        "plant-based vegetarian": [1.0, 0.0, 0.0, 0.0],
        "vegetarian meals daily": [0.99, 0.1, 0.0, 0.0],  # cosine ~ 0.995 -> duplicate
        "allergic to peanuts": [0.0, 1.0, 0.0, 0.0],     # orthogonal -> preserved
    })
    n1 = Node("Health", 1, 1, "Follows a plant-based vegetarian diet. Allergic to peanuts.")
    n2 = Node("Health", 2, 2, "Eats vegetarian meals daily.")

    # Exact-only dedupe retains both paraphrases because wording differs
    exact_items, exact_removed = dedupe([n1, n2])
    assert exact_removed == 0 and len(exact_items) == 2

    # Semantic dedupe drops older paraphrase while keeping "Allergic to peanuts."
    sem_items, sem_removed = dedupe([n1, n2], embedder=emb, sim_threshold=0.88)
    assert sem_removed == 1
    assert [(n.node_id, txt) for n, txt in sem_items] == [
        ("Health#1", "Allergic to peanuts."),
        ("Health#2", "Eats vegetarian meals daily."),
    ]
    assert variant("V10-EXACT").semantic_dedupe_sim == 0.0


def test_chainrsum_engine_uses_semantic_dedupe_by_default():
    emb = SemanticStubEmbed({
        "plant-based": [1.0, 0.0, 0.0, 0.0],
        "vegetarian": [0.98, 0.15, 0.0, 0.0],
        "diet": [1.0, 0.0, 0.0, 0.0],
    })
    st = MemoryStore(Database(":memory:"), profile="p", embed_model=emb.model)
    st.add_category(Category("Health", "diet", embedding=np.asarray([1, 0, 0, 0], "f4")))
    st.append(Node("Health", 0, 1, "Follows plant-based diet.", embedding=np.asarray([1, 0, 0, 0], "f4")))
    st.append(Node("Health", 0, 2, "Eats vegetarian food daily.", embedding=np.asarray([0.98, 0.15, 0, 0], "f4")))

    llm = CachedLLM(DummyLLM(sel_reply='["Health"]', suf_reply=False, nbr_reply=True), db=None)
    eng = ChainRsumEngine(llm, embedder=emb, store=st, log_db=Database(":memory:"),
                          cfg=ChainRsumConfig(semantic_dedupe_sim=0.88, anchors_per_chain=2))
    r = eng.respond([Turn(USER, "What is my diet?")])
    ded_ev = [e for e in r.trace if e["type"] == "dedupe"][0]
    assert ded_ev["removed_sentences"] == 1
    assert [i["node_id"] for i in r.retrieval.items] == ["Health#2"]


# ------------------------------------------------------- Semantic shared_with
def test_writer_creates_semantic_shared_links_across_related_categories():
    emb = SemanticStubEmbed({
        "health": [1.0, 0.0, 0.0, 0.0],
        "running": [0.96, 0.25, 0.0, 0.0],
        "routine": [0.0, 1.0, 0.0, 0.0],
        "jogging": [0.95, 0.30, 0.0, 0.0],
        "work": [0.0, 0.0, 1.0, 0.0],
        "bank": [0.0, 0.0, 1.0, 0.0],
    })
    st = MemoryStore(Database(":memory:"), profile="p", embed_model=emb.model)
    llm = CachedLLM(DummyLLM(pcat_queue=[
        json.dumps({"facts": [
            {"category": "Health", "speaker": "user", "fact": "Started morning running"},
            {"category": "Work", "speaker": "user", "fact": "Works at a bank"},
        ]}),
        json.dumps({"facts": [
            {"category": "Routine", "speaker": "user", "fact": "Daily jogging keeps energy high"},
        ]}),
    ]), db=None)

    cfg = ChainRsumConfig(gamma=0.64, shared_link_sim=0.80, hierarchy=False)
    write_session(Session([Turn(USER, "running & bank")], 1), st, llm, emb, cfg=cfg)
    n2 = write_session(Session([Turn(USER, "daily jogging")], 2), st, llm, emb, cfg=cfg)
    assert len(n2) == 1 and n2[0].category == "Routine"
    # Routine overlaps semantically with Health (~0.999) but not Work (0.0)
    assert n2[0].shared_with == ["Health"]
    assert [x.node_id for x in st.shared_links(st.last_node("Health"))] == ["Routine#1"]


# ------------------------------------------------------- P_sel cosine safety net
def test_psel_cosine_safety_net_rescues_false_negative_and_skips_chitchat():
    emb = SemanticStubEmbed({
        "career question": [0.0, 1.0, 0.0, 0.0],
        "hi hello": [0.0, 0.0, 0.0, 1.0],
    })
    st = MemoryStore(Database(":memory:"), profile="p", embed_model=emb.model)
    st.add_category(Category("Health", "diet", embedding=np.asarray([1, 0, 0, 0], "f4")))
    st.add_category(Category("Work", "job", embedding=np.asarray([0, 1, 0, 0], "f4")))
    st.append(Node("Health", 0, 1, "Eats vegetables.", embedding=np.asarray([1, 0, 0, 0], "f4")))
    st.append(Node("Work", 0, 1, "Senior engineer.", embedding=np.asarray([0, 1, 0, 0], "f4")))

    # LLM falsely returns [] for career question -> safety net rescues Work
    llm = CachedLLM(DummyLLM(sel_reply="[]", suf_reply=True), db=None)
    tr = Trace()
    res = search("career question", st, llm, emb, FULL, tr)
    assert res.categories == ["Work"] and [n.node_id for n in res.nodes] == ["Work#1"]
    assert tr.of_type("sel_rescue")[0]["categories"] == ["Work"]

    # Small talk ("hi hello") has cosine 0.0 < threshold -> NOT rescued
    tr_chat = Trace()
    res_chat = search("hi hello", st, llm, emb, FULL, tr_chat)
    assert res_chat.nodes == [] and res_chat.stop_reason == "no_categories"
    assert not tr_chat.of_type("sel_rescue")

    # Threshold <= 0 disables safety net even for matching vectors
    tr_off = Trace()
    res_off = search("career question", st, llm, emb, ChainRsumConfig(sel_fallback_sim=0.0), tr_off)
    assert res_off.stop_reason == "no_categories"

