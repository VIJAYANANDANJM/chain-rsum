"""BM25 retrieval baseline (Rsum paper §5.3)."""
from __future__ import annotations

import pytest

from app.dialogue import ASSISTANT, USER, Session, Turn
from app.engines import BM25Engine, make_engine
from app.llm.cache import CachedLLM
from tests.conftest import FakeLLM

S1 = Session([Turn(USER, "I adopted a dog named Bruno last week."), Turn(ASSISTANT, "Congrats on Bruno!"),
              Turn(USER, "I work as a nurse at the city hospital."), Turn(ASSISTANT, "That's demanding work.")], 1)
S2 = Session([Turn(USER, "We watched a cricket match yesterday."), Turn(ASSISTANT, "Who won?")], 2)


def test_retrieves_top_k_relevant_utterances_in_order():
    llm = FakeLLM(["You adopted Bruno."])
    eng = BM25Engine(CachedLLM(llm, db=None), k=2)
    eng.write(S1)
    eng.write(S2)
    reply = eng.respond([Turn(USER, "What is my dog's name?")])
    items = reply.retrieval.items
    assert items[0]["text"] == "User: I adopted a dog named Bruno last week." and items[0]["session_id"] == 1
    assert len(items) <= 2 and reply.usage["total_calls"] == 1
    prompt = llm.calls[0]["messages"][-1]["content"]
    assert "Relevant context: User: I adopted a dog named Bruno" in prompt
    assert prompt.rstrip().endswith("So the response to the user is:")


def test_no_overlap_retrieves_nothing():
    eng = BM25Engine(CachedLLM(FakeLLM(["ok"]), db=None))
    eng.write(S1)
    r = eng.respond([Turn(USER, "Hello!")])
    assert r.retrieval.items == [] and r.retrieval.tokens == 0


def test_state_roundtrip_and_engine_spec():
    eng = make_engine("bm25:5", CachedLLM(FakeLLM([]), db=None))
    assert isinstance(eng, BM25Engine) and eng.k == 5
    eng.write(S1)
    eng2 = make_engine("bm25", CachedLLM(FakeLLM([]), db=None))
    eng2.load_state(eng.get_state())
    assert len(eng2.docs) == 4 and eng2.k == 3
    with pytest.raises(ValueError):
        make_engine("bm25:abc", None)
