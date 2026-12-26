"""ChainRsum write path (W1-W8) and MemoryStore, offline with fakes."""
from __future__ import annotations

import json
import re
import sqlite3

import numpy as np
import pytest

from app.db import Database
from app.dialogue import USER, Session, Turn
from app.llm.base import ChatResult, LLMError
from app.llm.cache import CachedLLM
from app.memory.models import Category, Node
from app.memory.store import MemoryStore
from app.pipeline.categorizer import validate_facts
from app.pipeline.config import ChainRsumConfig
from app.pipeline.updater import compute_delta, strip_output_label
from app.pipeline.writer import write_session
from app.presets import HEALTH_WORK
from app.trace import Trace

S1, S2 = HEALTH_WORK["sessions"]

# ---------------------------------------------------------------- fakes
TOPICS = [
    ("health", "diet", "meat", "vegetarian", "weight", "running", "fitness", "exercise"),
    ("work", "bank", "analyst", "manager", "job", "career", "promoted"),
    ("pet", "dog", "cat"),
]


class KeywordEmbed:
    """Vector = keyword counts per topic (+1 'other' dim): same-topic texts are similar."""
    provider, model = "fake", "kw-emb"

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

    def embed_one(self, t):
        return self.embed([t])[0]


class ScriptedLLM:
    """P_cat -> next scripted fact list; P_m -> deterministic summary of prev + facts."""
    provider, model = "fake", "scripted"

    def __init__(self, pcat_replies, fail_pm_for=()):
        self.pcat = list(pcat_replies)
        self.fail_pm_for = set(fail_pm_for)
        self.prompts: list[str] = []

    def list_models(self):
        return [self.model]

    def chat(self, messages, temperature=0.0, json_mode=False, max_tokens=None, purpose=""):
        p = messages[0]["content"]
        self.prompts.append(p)
        if "memory manager" in p:
            text = self.pcat.pop(0)
        else:
            cat = re.search(r"ONE category: (.+)\.", p).group(1)
            if cat in self.fail_pm_for:
                raise LLMError("HTTP 500")
            prev = re.search(r"\[Previous Memory\] (.*)\n\[New Facts\]", p, re.S).group(1)
            facts = re.findall(r"- \((?:user|bot)\) (.+)", p)
            base = "" if prev == "none" else prev.rstrip(".") + ". "
            text = "**Updated Memory**: " + base + ". ".join(facts) + "."
        return ChatResult(text=text, provider=self.provider, model=self.model)


def pcat(*facts):
    return json.dumps({"facts": [{"category": c, "speaker": "user", "fact": f} for c, f in facts]})


@pytest.fixture
def store(tmp_path):
    return MemoryStore(Database(tmp_path / "m.db"), profile="p1", embed_model="kw-emb")


def _write_s1_s2(store, s2_facts=None):
    llm = CachedLLM(ScriptedLLM([
        pcat(("Health", "eats meat daily"), ("Health", "wants to lose weight"),
             ("Work", "analyst at a bank")),
        s2_facts or pcat(("Fitness", "started running"), ("Diet", "became vegetarian"),
                         ("Career", "promoted to manager at the bank")),
    ]), db=None)
    emb = KeywordEmbed()
    tr = Trace()
    n1 = write_session(S1, store, llm, emb, ChainRsumConfig(gamma=0.64), tr)
    n2 = write_session(S2, store, llm, emb, ChainRsumConfig(gamma=0.64), tr)
    return n1, n2, tr, llm, emb


# ---------------------------------------------------------------- store
def test_store_append_assigns_versions_and_never_overwrites(store):
    a = store.append(Node("Work", 0, 1, "analyst at a bank"))
    b = store.append(Node("Work", 0, 2, "manager at a bank"))
    assert (a.version, b.version) == (1, 2)
    chain = store.chain("Work")
    assert [n.text for n in chain] == ["analyst at a bank", "manager at a bank"]
    assert store.get("Work#1").text == "analyst at a bank"
    with pytest.raises(sqlite3.IntegrityError):  # a second v1 cannot be written
        store.db.execute("INSERT INTO nodes(profile, category, version, session_id, text) "
                         "VALUES ('p1','Work',1,'9','overwrite!')")
    assert store.get("Work#1").text == "analyst at a bank"


def test_store_neighbors_and_shared_links(store):
    for i in range(1, 4):
        store.append(Node("Health", 0, i, f"h{i}", shared_with=["Diet"] if i == 2 else []))
    store.append(Node("Diet", 0, 2, "d1", shared_with=["Health"]))
    mid = store.get("Health#2")
    assert [n.node_id for n in store.neighbors(mid)] == ["Health#1", "Health#3"]
    assert [n.node_id for n in store.neighbors(store.get("Health#1"))] == ["Health#2"]
    assert [n.node_id for n in store.shared_links(mid)] == ["Diet#1"]


def test_store_profiles_are_isolated_and_delete(tmp_path):
    db = Database(tmp_path / "m.db")
    a, b = MemoryStore(db, "alice"), MemoryStore(db, "bob")
    a.add_category(Category("Work", "x", np.ones(3, dtype=np.float32)))
    a.append(Node("Work", 0, 1, "t"))
    a.save_engine_state("rsum", {"memory": "m"})
    assert b.categories() == [] and b.node_count() == 0 and b.load_engine_state("rsum") is None
    assert np.allclose(a.categories()[0].embedding, 1)
    a.delete_all()
    assert a.node_count() == 0 and a.categories() == [] and a.load_engine_state("rsum") is None


# ----------------------------------------------------------- write path
def test_health_work_write_path_builds_versioned_chains(store):
    n1, n2, tr, llm, _ = _write_s1_s2(store)
    assert [n.node_id for n in n1] == ["Health#1", "Work#1"]
    # Fitness/Diet merge into Health; Career merges into Work (cosine >= γ)
    assert sorted(n.node_id for n in n2) == ["Health#2", "Work#2"]
    assert store.category_names() == ["Health", "Work"]

    health = store.chain("Health")
    assert "eats meat daily" in health[0].text and "vegetarian" not in health[0].text  # v1 untouched
    assert "eats meat daily" in health[1].text and "became vegetarian" in health[1].text
    assert health[1].session_id == 2 and health[1].embedding is not None
    assert health[0].delta == "initial version" and "vegetarian" in health[1].delta
    assert not health[1].text.lower().startswith("**updated memory")  # label stripped

    # P_m for v2 received the previous node text (recursion per chain)
    pm2 = [p for p in llm.inner.prompts if "ONE category: Health." in p][1]
    assert "[Previous Memory] eats meat daily" in pm2
    assert "at most 6 sentences" in pm2
    assert "do not add details" in pm2  # design update D3: grounded P_m

    merges = [e for e in tr.of_type("category_assigned") if e["action"] == "merged"]
    assert {(e["label"], e["assigned_to"]) for e in merges} == {
        ("Fitness", "Health"), ("Diet", "Health"), ("Career", "Work")}
    assert all(e["similarity"] >= 0.64 for e in merges)
    assert [e["type"] for e in tr.events].count("node_created") == 4


def test_existing_category_list_is_passed_to_pcat(store):
    _, _, _, llm, _ = _write_s1_s2(store)
    pcat2 = [p for p in llm.inner.prompts if "memory manager" in p][1]
    assert "- Health: eats meat daily; wants to lose weight" in pcat2
    assert "- Work: analyst at a bank" in pcat2


def test_unrelated_label_creates_new_chain_and_untouched_categories_get_no_node(store):
    _, n2, tr, _, _ = _write_s1_s2(store, s2_facts=pcat(("Pets", "adopted a dog")))
    assert [n.node_id for n in n2] == ["Pets#1"]
    assert len(store.chain("Health")) == 1 and len(store.chain("Work")) == 1
    created = [e for e in tr.of_type("category_assigned") if e["label"] == "Pets"][0]
    assert created["action"] == "created" and created["similarity"] < 0.64


def test_shared_fact_marks_nodes_shared_with(store):
    _, n2, _, _, _ = _write_s1_s2(store, s2_facts=pcat(
        ("Health", "walks to the bank every day"), ("Work", "walks to the bank every day")))
    by = {n.category: n for n in n2}
    assert by["Health"].shared_with == ["Work"] and by["Work"].shared_with == ["Health"]
    assert [n.node_id for n in store.shared_links(by["Health"])] == ["Work#2"]


def test_malformed_pcat_twice_falls_back_to_no_new_facts(store):
    llm = CachedLLM(ScriptedLLM(["not json", '{"oops": 1}']), db=None)
    tr = Trace()
    nodes = write_session(S1, store, llm, KeywordEmbed(), trace=tr)
    assert nodes == [] and store.node_count() == 0
    ev = tr.of_type("facts_extracted")[0]
    assert ev["parse_ok"] is False and ev["attempts"] == 2


def test_failed_pm_skips_only_that_category(store):
    llm = CachedLLM(ScriptedLLM([pcat(("Health", "eats meat"), ("Work", "analyst at a bank"))],
                                fail_pm_for={"Work"}), db=None)
    tr = Trace()
    nodes = write_session(S1, store, llm, KeywordEmbed(), trace=tr)
    assert [n.node_id for n in nodes] == ["Health#1"]
    assert tr.of_type("node_skipped")[0]["category"] == "Work"


def test_node_embeddings_are_batched(store):
    _, _, _, _, emb = _write_s1_s2(store)
    # per session: 1 call for new labels (if any) + 1 call for all new node texts
    assert emb.calls == 4


# --------------------------------------------------------------- helpers
def test_validate_facts_shapes():
    assert len(validate_facts([{"category": "A", "fact": "x"}])) == 1
    assert len(validate_facts({"facts": [{"category": "A", "fact": "x", "speaker": "bot"}]})) == 1
    assert validate_facts([]) == []
    assert validate_facts({"category": "A", "fact": "x"})[0].speaker == "user"
    with pytest.raises(ValueError):
        validate_facts([{"category": "", "fact": ""}])
    with pytest.raises(ValueError):
        validate_facts("nope")


def test_compute_delta_and_label_strip():
    assert compute_delta("none", "Eats meat.") == "initial version"
    assert compute_delta("Eats meat. Wants to lose weight.",
                         "Now vegetarian (previously ate meat). Wants to lose weight.") == \
        "Now vegetarian (previously ate meat)."
    assert compute_delta("A b.", "a B.") == "no new sentences (rephrased)"
    assert strip_output_label("[Updated Memory] Works at a bank.") == "Works at a bank."


def test_preprocess_drops_empty_turns(store):
    s = Session([Turn(USER, "  hi   there "), Turn(USER, "   ")], session_id=7)
    llm = CachedLLM(ScriptedLLM([pcat()]), db=None)
    tr = Trace()
    write_session(s, store, llm, KeywordEmbed(), trace=tr)
    assert tr.of_type("session_received")[0]["turns"] == 1
    assert "User: hi there" in llm.inner.prompts[0]


def test_shared_fact_links_ignore_case_and_punctuation(store):
    _, n2, _, _, _ = _write_s1_s2(store, s2_facts=pcat(
        ("Health", "Walks to the bank every day."), ("Work", "walks to the bank every day")))
    by = {n.category: n for n in n2}
    assert by["Health"].shared_with == ["Work"] and by["Work"].shared_with == ["Health"]


def test_within_category_fact_dedupe_ignores_case_and_punctuation(store):
    llm = CachedLLM(ScriptedLLM([pcat(
        ("Health", "Eats meat daily."), ("Health", "eats meat daily"))]), db=None)
    nodes = write_session(S1, store, llm, KeywordEmbed(), ChainRsumConfig(gamma=0.64))
    assert len(nodes) == 1
    pm = [p for p in llm.inner.prompts if "ONE category: Health." in p][0]
    assert pm.lower().count("eats meat daily") == 1


def test_no_orphan_category_when_pm_fails_or_embed_fails(store):
    # Case 1: P_m fails for a brand-new category -> no orphan category left behind.
    llm = CachedLLM(ScriptedLLM([pcat(("Pets", "adopted a dog"))], fail_pm_for={"Pets"}), db=None)
    tr = Trace()
    nodes = write_session(S1, store, llm, KeywordEmbed(), trace=tr)
    assert nodes == [] and store.categories() == []
    assert tr.of_type("node_skipped")[0]["category"] == "Pets"

    # Case 2: node embedding fails after assign_categories -> no orphan category left behind.
    class FailOnSecondEmbed(KeywordEmbed):
        def __init__(self):
            super().__init__()
            self._entries = 0

        def embed(self, texts):
            self._entries += 1
            if self._entries == 2:
                raise LLMError("embedding outage")
            return super().embed(texts)

    llm2 = CachedLLM(ScriptedLLM([pcat(("Pets", "adopted a dog"))]), db=None)
    with pytest.raises(LLMError, match="embedding outage"):
        write_session(S1, store, llm2, FailOnSecondEmbed())
    assert store.categories() == [] and store.node_count() == 0


def test_embed_model_mismatch_raises_clear_error(tmp_path):
    db = Database(tmp_path / "mm.db")
    st = MemoryStore(db, profile="p1", embed_model="gemini-embedding-001")
    st.add_category(Category("Health", "x", np.ones(4, dtype=np.float32)))
    st.append(Node("Health", 0, 1, "runs", embedding=np.ones(4, dtype=np.float32)))

    other = MemoryStore(db, profile="p1", embed_model="all-MiniLM-L6-v2")
    with pytest.raises(ValueError, match="Embedding model mismatch"):
        write_session(S1, other, CachedLLM(ScriptedLLM([]), db=None), KeywordEmbed())


def test_k_cap_retries_once_and_records_trace_metadata():
    class VerboseLLM:
        provider, model = "fake", "verbose"

        def __init__(self):
            self.calls = []

        def list_models(self):
            return [self.model]

        def chat(self, messages, temperature=0.0, json_mode=False, max_tokens=None):
            p = messages[0]["content"]
            self.calls.append(p)
            if "AI memory manager" in p:
                return ChatResult(text=pcat(("Health", "runs")), provider="fake", model="verbose")
            if "Compress the following memory" in p:
                return ChatResult(text="One. Two.", provider="fake", model="verbose")
            return ChatResult(text="A. B. C. D.", provider="fake", model="verbose")

    st = MemoryStore(Database(":memory:"), profile="p", embed_model="kw-emb")
    llm = CachedLLM(VerboseLLM(), db=None)
    tr = Trace()
    nodes = write_session(S1, st, llm, KeywordEmbed(), ChainRsumConfig(K=2), tr)
    assert nodes[0].text == "One. Two."
    ev = tr.of_type("node_created")[0]
    assert ev["k_retried"] is True and ev["sentence_count"] == 2 and ev["over_k_cap"] is False
    assert any("Compress the following memory" in p for p in llm.inner.calls)


def test_ungrounded_pm_omits_step5(store):
    llm = CachedLLM(ScriptedLLM([pcat(("Health", "eats meat daily"))]), db=None)
    write_session(S1, store, llm, KeywordEmbed(), ChainRsumConfig(grounded_pm=False))
    pm = [p for p in llm.inner.prompts if "ONE category: Health." in p][0]
    assert "do not add details" not in pm


def test_speaker_separation_instructions_present_in_pm_and_pcat(store):
    llm = CachedLLM(ScriptedLLM([pcat(("Health", "eats meat daily"))]), db=None)
    write_session(S1, store, llm, KeywordEmbed(), ChainRsumConfig())
    pcat_prompt = [p for p in llm.inner.prompts if "memory manager" in p][0]
    pm_prompt = [p for p in llm.inner.prompts if "ONE category: Health." in p][0]
    assert 'never assign an assistant action' in pcat_prompt.lower()
    assert 'always separate speakers into labeled "user:" and "bot:" sections' in pm_prompt.lower()
