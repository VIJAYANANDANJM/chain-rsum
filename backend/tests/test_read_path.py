"""ChainRsum read path (R1-R10): spec §7 scenario, stop conditions, ablations. Offline."""
from __future__ import annotations

import json
import re

from dataclasses import replace

import numpy as np
import pytest

from app.db import Database
from app.dialogue import ASSISTANT, USER, Turn
from app.engines import ChainRsumEngine, make_engine
from app.llm.base import ChatResult
from app.llm.cache import CachedLLM
from app.memory.models import Category, Node
from app.memory.store import MemoryStore
from app.pipeline.config import FULL, VARIANTS, variant
from app.pipeline.context import build_prompt, dedupe, render_memory
from app.pipeline.searcher import search
from app.trace import Trace

QA, QB, QC = ("What should I cook tonight?", "What was my job before the promotion?",
              "Hello, how are you?")
Q_VEC = {QA: [0.2, 1, 0, 0], QB: [0, 0, 0.2, 1], QC: [0.5, 0.5, 0.5, 0.5]}


class VecEmbed:
    provider, model = "fake", "vec"

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return np.asarray([Q_VEC.get(t, [0, 0, 0, 1]) for t in texts], dtype=np.float32)


class JudgeLLM:
    """Answers P_sel / P_suf / P_nbr / P_r by simple rules over the prompt text."""
    provider, model = "fake", "judge"

    def __init__(self, sel=None, suf=None, nbr=None, raw_sel=None):
        self.sel = sel or {QA: ["Health"], QB: ["Work"], QC: []}
        self.suf = suf or (lambda q, mem: q != QB or "analyst" in mem.lower())
        self.nbr = nbr or (lambda q, cand: "analyst" in cand.lower())
        self.raw_sel = raw_sel
        self.kinds: list[str] = []
        self.prompts: list[str] = []

    def list_models(self):
        return [self.model]

    def chat(self, messages, temperature=0.0, json_mode=False, max_tokens=None, purpose=""):
        p = messages[-1]["content"] if messages[-1]["role"] == "user" else messages[0]["content"]
        p = messages[0]["content"] if "Reply again" in p else p
        q = re.search(r"\[(?:User message|User query)\] (.*)", p).group(1).strip()
        self.prompts.append(p)
        if "list the categories" in p:
            self.kinds.append("P_sel")
            out = self.raw_sel if self.raw_sel is not None else json.dumps({"categories": self.sel[q]})
        elif "can you fully answer" in p:
            self.kinds.append("P_suf")
            mem = p.split("[Memory, in chronological order]")[1].split("[User message]")[0]
            out = json.dumps({"sufficient": self.suf(q, mem), "missing": "" if self.suf(q, mem) else "x"})
        elif "candidate memory node" in p:
            self.kinds.append("P_nbr")
            cand = p.split("[Candidate node]")[1].split("[User message]")[0]
            out = json.dumps({"add": self.nbr(q, cand), "reason": "r"})
        else:
            self.kinds.append("P_r")
            out = "Assistant: You were an analyst."
        return ChatResult(text=out, provider=self.provider, model=self.model)


def make_store(db=None) -> MemoryStore:
    st = MemoryStore(db or Database(":memory:"), profile="p", embed_model="vec")
    st.add_category(Category("Health", "eats meat daily; wants to lose weight"))
    st.add_category(Category("Work", "analyst at a bank"))
    v = lambda *x: np.asarray(x, dtype=np.float32)  # noqa: E731
    st.append(Node("Health", 0, 1, "Eats meat daily. Wants to lose weight.", embedding=v(1, 0, 0, 0)))
    st.append(Node("Work", 0, 1, "Analyst at a bank.", embedding=v(0, 0, 1, 0)))
    st.append(Node("Health", 0, 2, "Now vegetarian (previously ate meat). Runs. Wants to lose weight.",
                   embedding=v(0.3, 1, 0, 0)))
    st.append(Node("Work", 0, 2, "Manager at a bank.", embedding=v(0, 0, 0.3, 1)))
    return st


# Loop-mechanics tests use the spec's original single-anchor start (V9-SPEC) so that
# expansion and stop conditions are exercised; the full system's start context
# (top-k ∪ newest, design update D2) is tested separately below.
SPEC = VARIANTS["V9-SPEC"]


def run(query, cfg=SPEC, judge=None, store=None, db=None):
    judge = judge or JudgeLLM()
    llm = CachedLLM(judge, db=None)
    tr = Trace()
    res = search(query, store or make_store(), llm, VecEmbed(), cfg, tr, db=db)
    return res, tr, judge


def ids(nodes):
    return [n.node_id for n in nodes]


# ------------------------------------------------------- spec §7 scenario
def test_question_A_uses_health_v2_only():
    res, tr, j = run(QA)
    assert ids(res.nodes) == ["Health#2"] and res.stop_reason == "sufficient"
    assert res.roles == {"Health#2": "anchor"}
    assert j.kinds == ["P_sel", "P_suf"]
    assert tr.of_type("anchor")[0]["node_id"] == "Health#2"


def test_question_B_expands_work_v2_to_v1():
    res, tr, j = run(QB)
    assert ids(res.nodes) == ["Work#1", "Work#2"]           # chronological order
    assert res.roles == {"Work#2": "anchor", "Work#1": "neighbour"}
    assert res.stop_reason == "sufficient"
    assert j.kinds == ["P_sel", "P_suf", "P_nbr", "P_suf"]
    suf = tr.of_type("sufficiency")
    assert [s["sufficient"] for s in suf] == [False, True]
    assert tr.of_type("expand")[0] == tr.of_type("expand")[0] | {"node_id": "Work#1", "added": True}


def test_question_C_retrieves_nothing():
    res, tr, j = run(QC)
    assert res.nodes == [] and res.stop_reason == "no_categories"
    assert j.kinds == ["P_sel"]
    assert tr.of_type("stop_reason")[0]["reason"] == "no_categories"


def test_judge_calls_are_logged(tmp_path):
    db = Database(tmp_path / "j.db")
    run(QB, db=db)
    rows = db.query_all("SELECT prompt_name FROM judge_log ORDER BY id")
    assert [r["prompt_name"] for r in rows] == ["P_sel", "P_suf", "P_nbr", "P_suf"]


# ---------------------------------------------------- stop conditions
def test_stop_exhausted_when_no_neighbour_helps_and_skips_redundant_sufficiency():
    res, _, j = run(QB, judge=JudgeLLM(nbr=lambda q, c: False))
    assert res.stop_reason == "exhausted" and ids(res.nodes) == ["Work#2"]
    assert j.kinds == ["P_sel", "P_suf", "P_nbr"]  # memory unchanged -> no second P_suf


def test_stop_t_max_on_long_chain():
    st = MemoryStore(Database(":memory:"), "p")
    st.add_category(Category("Work", "jobs"))
    for i in range(1, 11):
        st.append(Node("Work", 0, i, f"Job number {i}.", embedding=np.asarray(
            [0, 0, 0.2, 1] if i == 10 else [0, 0, 1, 0], dtype=np.float32)))
    cfg = replace(SPEC, t_max=3)
    res, tr, j = run(QB, cfg=cfg, store=st,
                     judge=JudgeLLM(suf=lambda q, m: False, nbr=lambda q, c: True))
    assert res.stop_reason == "t_max"
    assert j.kinds.count("P_suf") == 3
    assert ids(res.nodes) == ["Work#7", "Work#8", "Work#9", "Work#10"]


def test_terminates_when_everything_is_visited():
    res, _, _ = run(QB, judge=JudgeLLM(suf=lambda q, m: False, nbr=lambda q, c: True))
    assert res.stop_reason == "exhausted" and ids(res.nodes) == ["Work#1", "Work#2"]


def _shared_store():
    st = MemoryStore(Database(":memory:"), "p")
    st.add_category(Category("Work", "x"))
    st.add_category(Category("Hobby", "y"))
    st.append(Node("Work", 0, 1, "Manager at a bank.", embedding=np.asarray([0, 0, 0.3, 1], "f4"),
                   shared_with=["Hobby"]))
    st.append(Node("Hobby", 0, 1, "Was an analyst before, now plays chess.",
                   embedding=np.asarray([1, 0, 0, 0], "f4"), shared_with=["Work"]))
    return st


def test_shared_node_fallback_only_in_v9():
    judge = lambda: JudgeLLM(nbr=lambda q, c: True)  # noqa: E731
    res, tr, _ = run(QB, cfg=VARIANTS["V9"], store=_shared_store(), judge=judge())
    assert ids(res.nodes) == ["Work#1", "Hobby#1"] and res.roles["Hobby#1"] == "shared"
    assert tr.of_type("shared_jump") and res.stop_reason == "sufficient"
    res8, _, _ = run(QB, cfg=VARIANTS["V8"], store=_shared_store(), judge=judge())
    assert ids(res8.nodes) == ["Work#1"] and res8.stop_reason == "exhausted"


# ----------------------------------------------------------- ablations
def test_v1_latest_all_and_v2_all_nodes_make_no_judge_calls():
    r1, _, j1 = run(QB, cfg=variant("V1"))
    assert ids(r1.nodes) == ["Health#2", "Work#2"] and j1.kinds == []
    r2, _, j2 = run(QB, cfg=variant("V2"))
    assert ids(r2.nodes) == ["Health#1", "Health#2", "Work#1", "Work#2"] and j2.kinds == []


def test_v4_newest_of_selected_chains():
    r, _, j = run(QB, cfg=variant("V4"))
    assert ids(r.nodes) == ["Work#2"] and j.kinds == ["P_sel"]


def test_v6_start_context_only():
    r, _, j = run(QB, cfg=variant("V6"))
    assert ids(r.nodes) == ["Work#1", "Work#2"]  # top-2 similar (the whole chain here)
    assert r.stop_reason == "anchor_only" and j.kinds == ["P_sel"]


def test_v7_one_direction_expands_only_to_older_versions():
    st = make_store()
    st.append(Node("Work", 0, 3, "Director at a bank. Previously analyst.",
                   embedding=np.asarray([0, 0, 0, 0.1], "f4")))
    # anchor = Work#2; newer Work#3 mentions analyst, older Work#1 too
    one = dict(anchors_per_chain=1, include_newest=False)  # isolate the direction rule
    r7, tr7, _ = run(QB, cfg=replace(variant("V7"), **one), store=st)
    assert [e["node_id"] for e in tr7.of_type("expand")] == ["Work#1"]
    r8, tr8, _ = run(QB, cfg=replace(variant("V8"), **one), store=st)
    assert {e["node_id"] for e in tr8.of_type("expand")} == {"Work#1", "Work#3"}


def test_v11_fixed_k_without_sufficiency():
    st = make_store()
    st.append(Node("Work", 0, 3, "Director.", embedding=np.asarray([0, 0, 0, 0.1], "f4")))
    cfg = replace(variant("V11"), anchors_per_chain=1, include_newest=False, fixed_k=3)
    r, _, j = run(QB, cfg=cfg, store=st, judge=JudgeLLM(nbr=lambda q, c: True))
    assert "P_suf" not in j.kinds and len(r.nodes) == 3 and r.stop_reason == "fixed_k"
    assert variant("V11").sufficiency is False and variant("V11").fixed_k == 4


def test_unknown_variant():
    with pytest.raises(ValueError):
        variant("V99")


def test_pselect_malformed_falls_back_to_all_categories():
    res, tr, _ = run(QB, judge=JudgeLLM(raw_sel="garbage"))
    assert tr.of_type("categories_selected")[0]["parse_ok"] is False
    assert set(res.categories) == {"Health", "Work"}


def test_pselect_ignores_unknown_names_and_matches_case():
    res, _, _ = run(QB, judge=JudgeLLM(sel={QB: ["work", "Astronomy"]}))
    assert res.categories == ["Work"]


def test_empty_memory_makes_no_calls():
    res, _, j = run(QA, store=MemoryStore(Database(":memory:"), "empty"))
    assert res.stop_reason == "no_memory" and j.kinds == []


# --------------------------------------------------- dedupe + context
def test_dedupe_keeps_newest_full_and_trims_older():
    st = make_store()
    items, removed = dedupe([st.get("Health#1"), st.get("Health#2")])
    assert removed == 1
    assert [(n.node_id, t) for n, t in items] == [
        ("Health#1", "Eats meat daily."),
        ("Health#2", "Now vegetarian (previously ate meat). Runs. Wants to lose weight.")]
    dup = Node("X", 1, 1, "Same.")
    dup2 = Node("X", 2, 2, "Same.")
    items, _ = dedupe([dup, dup2])
    assert [n.node_id for n, _ in items] == ["X#2"]  # fully covered older node dropped


def test_build_prompt_and_render_memory():
    ctx = [Turn(USER, "hi"), Turn(ASSISTANT, "hello"), Turn(USER, QB)]
    p = build_prompt("[Work v1, session 1] Analyst.", ctx)
    assert "[User query] " + QB in p and "User: hi\nAssistant: hello" in p
    assert "(start of conversation)" in build_prompt("none", [Turn(USER, QA)])
    assert render_memory([]) == "none"


# ------------------------------------------------------------- engine
def test_engine_end_to_end_question_B(tmp_path):
    db = Database(tmp_path / "e.db")
    judge = JudgeLLM()
    eng = ChainRsumEngine(CachedLLM(judge, db=None), embedder=VecEmbed(), store=make_store(),
                          log_db=db, run_id="unit", variant="V9-SPEC")
    reply = eng.respond([Turn(USER, QB)])
    assert reply.text == "You were an analyst."
    assert [i["node_id"] for i in reply.retrieval.items] == ["Work#1", "Work#2"]
    assert [i["role"] for i in reply.retrieval.items] == ["neighbour", "anchor"]
    assert reply.usage["total_calls"] == 5  # P_sel + 2 P_suf + P_nbr + P_r
    p_r = judge.prompts[-1]
    assert "[Work v1, session 1] Analyst at a bank." in p_r and "[User query] " + QB in p_r
    inj = [e for e in reply.trace if e["type"] == "memory_injected"][0]
    assert inj["stop_reason"] == "sufficient" and inj["tokens"] > 0
    assert db.query_one("SELECT COUNT(*) n FROM judge_log WHERE run_id='unit'")["n"] == 4


def test_engine_question_C_injects_nothing():
    judge = JudgeLLM()
    eng = ChainRsumEngine(CachedLLM(judge, db=None), embedder=VecEmbed(), store=make_store(),
                          log_db=Database(":memory:"))
    reply = eng.respond([Turn(USER, QC)])
    assert reply.retrieval.tokens == 0 and reply.retrieval.items == []
    assert "[Retrieved memory, in order] none" in judge.prompts[-1]


def test_make_engine_variant_spec():
    eng = make_engine("chainrsum:V4", CachedLLM(JudgeLLM(), None), embedder=VecEmbed(),
                      log_db=Database(":memory:"))
    assert eng.cfg.mode == "newest_selected" and eng.variant == "V4"
    with pytest.raises(ValueError):
        make_engine("rsum:V4", None)


def test_array_prompts_do_not_use_json_mode():
    """Groq's JSON mode rejects arrays (HTTP 400), so P_sel/P_cat must not use it."""
    seen = {}

    class Spy(JudgeLLM):
        def chat(self, messages, temperature=0.0, json_mode=False, max_tokens=None, purpose=""):
            r = super().chat(messages, temperature, json_mode, max_tokens, purpose)
            seen.setdefault(self.kinds[-1], set()).add(json_mode)
            return r

    run(QB, judge=Spy())
    assert seen["P_sel"] == {False} and seen["P_suf"] == {True} and seen["P_nbr"] == {True}


# ------------------------------------- design update D2: top-k ∪ newest start
Q_OUTDATED = "Something meaty or not for dinner?"  # embeds closer to the OLD diet version
Q_VEC[Q_OUTDATED] = [1, 0.15, 0, 0]


def _always_sufficient():
    # like the live failure: the judge accepts whatever memory it is shown
    return JudgeLLM(sel={Q_OUTDATED: ["Health"]}, suf=lambda q, m: True)


def test_spec_start_reproduces_the_outdated_anchor_failure():
    res, tr, _ = run(Q_OUTDATED, cfg=SPEC, judge=_always_sufficient())
    assert ids(res.nodes) == ["Health#1"]           # only the old "eats meat" version
    assert "vegetarian" not in res.nodes[0].text.lower()


def test_full_start_always_includes_the_newest_version():
    st = make_store()
    st.append(Node("Health", 0, 3, "Vegan now (previously vegetarian).",
                   embedding=np.asarray([0, 0.2, 0, 0], "f4")))
    full1 = replace(FULL, anchors_per_chain=1)
    res, tr, j = run(Q_OUTDATED, cfg=full1, judge=_always_sufficient(), store=st)
    assert ids(res.nodes) == ["Health#1", "Health#3"]     # most similar + newest, chain order
    assert res.roles == {"Health#1": "anchor", "Health#3": "newest"}
    start = tr.of_type("anchor")[0]["start"]
    assert [(s["node_id"], s["reason"]) for s in start] == [("Health#1", "anchor"), ("Health#3", "newest")]
    assert j.kinds == ["P_sel", "P_suf"]                  # no extra LLM calls for the start context


def test_full_default_is_top2_plus_newest():
    assert (FULL.anchors_per_chain, FULL.include_newest) == (2, True)
    res, _, j = run(QB, cfg=FULL)
    assert ids(res.nodes) == ["Work#1", "Work#2"] and res.stop_reason == "sufficient"
    assert j.kinds == ["P_sel", "P_suf"]                  # history already in the start context


def test_newest_not_duplicated_when_also_most_similar():
    res, tr, _ = run(QA, cfg=replace(FULL, anchors_per_chain=1))
    assert ids(res.nodes) == ["Health#2"] and res.roles == {"Health#2": "anchor"}


def test_full_still_expands_when_start_is_not_enough():
    st = make_store()
    for v in (3, 4):
        st.append(Node("Work", 0, v, f"Manager at a bank, year {v}.", embedding=np.asarray([0, 0, 0.3, 1], "f4")))
    # expansion continues only through versions the judge accepts (spec): accept all here
    res, tr, j = run(QB, cfg=FULL, store=st, judge=JudgeLLM(nbr=lambda q, c: True))
    # start = Work#4 + Work#3 (most similar, newest included); Work#1 (analyst) is reached
    # by two reflective expansion steps through Work#2
    assert ids(res.nodes) == ["Work#1", "Work#2", "Work#3", "Work#4"]
    assert res.roles["Work#1"] == "neighbour" and res.roles["Work#2"] == "neighbour"
    assert j.kinds.count("P_suf") >= 2 and "P_nbr" in j.kinds and res.stop_reason == "sufficient"


def test_v9_spec_engine_spec():
    eng = make_engine("chainrsum:V9-spec", CachedLLM(JudgeLLM(), None), embedder=VecEmbed(),
                      log_db=Database(":memory:"))
    assert eng.variant == "V9-SPEC" and eng.cfg.anchors_per_chain == 1 and not eng.cfg.include_newest


def test_dedupe_prefers_newer_session_across_categories_and_numeric_ids():
    # Session 10 v1 must beat session 2 v2 across different categories (numeric session order).
    old = Node("Work", 2, 2, "Shared fact. Old detail.")
    newer = Node("Health", 1, 10, "Shared fact. New detail.")
    items, removed = dedupe([old, newer])
    assert removed == 1
    by_id = {n.node_id: t for n, t in items}
    assert by_id["Health#1"] == "Shared fact. New detail."
    assert by_id["Work#2"] == "Old detail."


def test_v11_flags_fixed_k_exceeded_at_start():
    # Default V11 has anchors_per_chain=2, include_newest=True, fixed_k=4.
    # Selecting both Health (2) and Work (2) starts with 4 nodes -> hits fixed_k at step 1.
    res, tr, j = run(QB, cfg=VARIANTS["V11"], judge=JudgeLLM(sel={QB: ["Health", "Work"]}))
    assert res.stop_reason == "fixed_k"
    stop = tr.of_type("stop_reason")[0]
    assert stop["fixed_k_exceeded_at_start"] is True
    assert "P_nbr" not in j.kinds and "P_suf" not in j.kinds


def test_search_rejects_embed_model_mismatch(tmp_path):
    db = Database(tmp_path / "sm.db")
    st = MemoryStore(db, profile="p", embed_model="gemini-embedding-001")
    st.add_category(Category("Work", "jobs"))
    st.append(Node("Work", 0, 1, "analyst", embedding=np.ones(4, dtype=np.float32)))
    other = MemoryStore(db, profile="p", embed_model="all-MiniLM-L6-v2")
    with pytest.raises(ValueError, match="Embedding model mismatch"):
        run(QB, store=other)


def test_cosine_dimension_mismatch_raises_clear_error():
    from app.llm.base import cosine
    with pytest.raises(ValueError, match="Embedding dimension mismatch"):
        cosine(np.ones(4, dtype=np.float32), np.ones(3, dtype=np.float32))


# ------------------------------------ Phase 1 fixes: P_sel context & dedupe
def test_psel_receives_recent_dialogue_context_and_logs_it(tmp_path):
    db = Database(tmp_path / "psel.db")
    judge = JudgeLLM(sel={QB: ["Work"]})
    ctx = [
        Turn(USER, "How is your new job going?"),
        Turn(ASSISTANT, "Busy, mostly programming."),
        Turn(USER, "Nice! I still work at the bank."),
        Turn(USER, QB),
    ]
    res, _, _ = run(QB, judge=judge, db=db)
    assert res.categories == ["Work"]
    assert "[Recent dialogue] (none)" in judge.prompts[0]

    judge2 = JudgeLLM(sel={QB: ["Work"]})
    tr = Trace()
    search(QB, make_store(), CachedLLM(judge2, db=None), VecEmbed(), SPEC, tr, db=db, context=ctx)
    assert "[Recent dialogue] User: How is your new job going?" in judge2.prompts[0]
    assert "Assistant: Busy, mostly programming." in judge2.prompts[0]
    assert "User: Nice! I still work at the bank." in judge2.prompts[0]
    assert "[User message] " + QB in judge2.prompts[0]
    rows = db.query_all("SELECT input_json FROM judge_log WHERE prompt_name='P_sel' ORDER BY id")
    assert "Nice! I still work at the bank." in json.loads(rows[-1]["input_json"])["recent_dialogue"]


def test_dedupe_overlap_mode_removes_paraphrases_but_keeps_speaker_and_negation():
    old = Node("Fitness", 1, 1,
               "User: Enjoys lifting weights at gym regularly.\n"
               "User: Eats meat daily.\n"
               "Bot: Enjoys lifting weights at gym regularly.")
    new = Node("Fitness", 2, 2,
               "User: Enjoys lifting weights regularly at the gym and prefers solo workouts.\n"
               "User: Does not eat meat daily.\n"
               "Bot: Joined a 24 hour gym.")
    items, removed = dedupe([old, new], mode="overlap", overlap_threshold=0.70)
    assert removed == 1  # only the User lifting-weights paraphrase is removed
    by_id = {n.node_id: t for n, t in items}
    assert "User: Eats meat daily." in by_id["Fitness#1"]
    assert "Bot: Enjoys lifting weights at gym regularly." in by_id["Fitness#1"]
    assert "lifting weights" not in by_id["Fitness#1"].split("Bot:")[0]


def test_dedupe_embed_mode_removes_semantic_repeat_and_respects_speaker_tag():
    class FakeSentEmbed:
        provider, model = "fake", "sent"

        def embed(self, texts):
            vecs = []
            for t in texts:
                low = t.lower()
                if "workout" in low or "lifting" in low:
                    vecs.append([1.0, 0.0])
                else:
                    vecs.append([0.0, 1.0])
            return np.asarray(vecs, dtype=np.float32)

    old = Node("Fitness", 1, 1, "User: Likes lifting weights. Bot: Likes lifting weights.")
    new = Node("Fitness", 2, 2, "User: Prefers workout routines.")
    items, removed = dedupe([old, new], mode="embed", embedder=FakeSentEmbed(), embed_threshold=0.85)
    assert removed == 1
    by_id = {n.node_id: t for n, t in items}
    assert by_id["Fitness#1"] == "Bot: Likes lifting weights."


def test_dedupe_preserves_speaker_prefix_when_first_sentence_dropped():
    old = Node("Fitness", 1, 1, "User: Goes to gym. Prefers solo workouts.\nBot: Signed up today.")
    new = Node("Fitness", 2, 2, "User: Goes to gym.")
    items, removed = dedupe([old, new], mode="exact")
    assert removed == 1
    by_id = {n.node_id: t for n, t in items}
    assert by_id["Fitness#1"] == "User: Prefers solo workouts. Bot: Signed up today."


def test_dedupe_invalid_mode_and_none_embedder():
    n = Node("A", 1, 1, "Hello.")
    with pytest.raises(ValueError, match="unknown dedupe mode"):
        dedupe([n], mode="bogus")
    items, removed = dedupe([n], mode="embed", embedder=None)
    assert removed == 0 and len(items) == 1


def test_pr_prompt_preserves_assistant_role_and_grounding_when_memory_is_none():
    ctx = [
        Turn(ASSISTANT, "Hello, sir, I'm calling from the administrative welfare center."),
        Turn(USER, "Yes,"),
    ]
    p = build_prompt("none", ctx)
    assert "You are the Assistant" in p
    assert 'if memory is "none"' in p
    assert "Do NOT invent" in p
    assert "Never switch roles or speak as the User" in p
    assert "[Retrieved memory, in order] none" in p
    assert "Assistant: Hello, sir, I'm calling from the administrative welfare center." in p
    assert "[User query] Yes," in p
