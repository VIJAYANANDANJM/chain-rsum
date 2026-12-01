"""Rsum baseline follows Algorithm 1: M0='none', M_i = LLM(S_i, M_{i-1}), r = LLM(C, M_N)."""
from __future__ import annotations

from app.dialogue import ASSISTANT, USER, Session, Turn
from app.engines import ContextOnlyEngine, RsumEngine, make_engine
from app.engines.base import clean_response
from app.presets import HEALTH_WORK
from app.trace import Trace
from app.llm.cache import CachedLLM
from tests.conftest import FakeLLM

S1, S2 = HEALTH_WORK["sessions"]


def test_rsum_recursion_uses_previous_memory_and_overwrites():
    llm = FakeLLM(["M1: eats meat; bank analyst", "M2: vegetarian; bank manager", "reply"])
    eng = RsumEngine(llm)
    tr = Trace()
    eng.write(S1, tr)
    eng.write(S2, tr)
    p1 = llm.calls[0]["messages"][0]["content"]
    p2 = llm.calls[1]["messages"][0]["content"]
    assert "[Previous Memory] none" in p1                      # M_0 = "none"
    assert "[Previous Memory] M1: eats meat; bank analyst" in p2  # M_1 fed into update 2
    assert "not exceed 20 sentences" in p1                     # Table 1 cap
    assert "I eat meat pretty much every day" in p1            # S_1 content
    assert eng.memory == "M2: vegetarian; bank manager"        # overwritten
    ups = tr.of_type("memory_updated")
    assert [u["before"] for u in ups] == ["none", "M1: eats meat; bank analyst"]
    assert llm.calls[0]["json_mode"] is False


def test_rsum_injects_whole_memory_every_query():
    llm = FakeLLM(["MEM", "hi there", "cook pasta"])
    eng = RsumEngine(CachedLLM(llm, db=None))  # wrapper does the metering, as in production
    eng.write(S1)
    r1 = eng.respond([Turn(USER, "Hello, how are you?")])
    r2 = eng.respond([Turn(USER, "What should I cook tonight?")])
    for r in (r1, r2):
        assert r.retrieval.memory_text == "MEM" and r.retrieval.tokens > 0
        assert r.usage["total_calls"] == 1
    prompt = llm.calls[1]["messages"][0]["content"]
    assert "[Previous Memory] MEM" in prompt and "User: Hello, how are you?" in prompt
    assert any(e["type"] == "response" for e in r1.trace)


def test_rsum_state_roundtrip():
    eng = RsumEngine(FakeLLM(["MEM1"]))
    eng.write(S1)
    eng2 = RsumEngine(FakeLLM([]))
    eng2.load_state(eng.get_state())
    assert eng2.memory == "MEM1" and eng2.history[0]["session_id"] == 1


def test_context_only_concatenates_past_sessions_without_llm_writes():
    llm = FakeLLM(["ok"])
    eng = make_engine("context_only", llm)
    assert isinstance(eng, ContextOnlyEngine)
    eng.write(S1)
    eng.write(S2)
    assert llm.calls == []
    eng.respond([Turn(USER, "What was my job before the promotion?")])
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "analyst at a bank" in prompt and "promoted to manager" in prompt
    assert prompt.rstrip().endswith("The response to user is:")


def test_clean_response():
    assert clean_response("Assistant: Sure thing!") == "Sure thing!"
    assert clean_response('"Hello there"') == "Hello there"
    assert clean_response("[Response] ok") == "ok"
    assert clean_response("Bots are fun.") == "Bots are fun."


def test_session_rejects_bad_speaker():
    import pytest
    with pytest.raises(ValueError):
        Session([Turn("Speaker 1", "x")])


def test_style_chat_adds_same_system_message_without_touching_paper_prompt():
    import pytest
    for cls in (RsumEngine, ContextOnlyEngine):
        llm = FakeLLM(["reply"])
        eng = cls(llm, style="chat")
        eng.respond([Turn(USER, "hi")])
        msgs = llm.calls[-1]["messages"]
        assert msgs[0]["role"] == "system" and "1-3 short sentences" in msgs[0]["content"]
        assert msgs[1]["role"] == "user"
        llm2 = FakeLLM(["reply"])
        cls(llm2).respond([Turn(USER, "hi")])
        assert [m["role"] for m in llm2.calls[-1]["messages"]] == ["user"]  # paper default
    with pytest.raises(ValueError):
        RsumEngine(FakeLLM([]), style="weird")
