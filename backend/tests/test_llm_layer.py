"""Unit tests for the provider-neutral LLM layer (no network)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from app.llm import meter
from app.llm.base import ChatResult, LLMError, cosine
from app.llm.cache import CachedEmbedder, CachedLLM
from app.llm.factory import ModelNotAvailable, resolve_model
from app.llm.json_utils import chat_json, parse_json
from app.llm.judge_log import judge_json
from app.llm.retry import RateLimiter
from tests.conftest import FakeEmbed, FakeLLM


# ---------------------------------------------------------------- parse_json
@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n["Health", "Work"]\n```', ["Health", "Work"]),
    ('<think>hmm {not json}</think>\n{"sufficient": true, "missing": ""}',
     {"sufficient": True, "missing": ""}),
    ('Sure! Here it is: {"add": false, "reason": "x"} Hope that helps.',
     {"add": False, "reason": "x"}),
    ("[]", []),
])
def test_parse_json_variants(text, expected):
    assert parse_json(text) == expected


@pytest.mark.parametrize("text", ["", "no json here", "{broken"])
def test_parse_json_rejects_garbage(text):
    with pytest.raises(ValueError):
        parse_json(text)


# ----------------------------------------------------------------- chat_json
def _validate_suf(x):
    if not isinstance(x, dict) or not isinstance(x["sufficient"], bool):
        raise ValueError("bad shape")
    return x


def test_chat_json_first_try():
    llm = FakeLLM(['{"sufficient": true, "missing": ""}'])
    r = chat_json(llm, [{"role": "user", "content": "q"}], validate=_validate_suf,
                  fallback={"sufficient": False}, schema_hint="{}")
    assert r.ok and r.attempts == 1 and r.value["sufficient"] is True
    assert llm.calls[0]["json_mode"] is True


def test_chat_json_retries_once_with_schema_then_succeeds():
    llm = FakeLLM(["I think yes", '{"sufficient": false, "missing": "old job"}'])
    r = chat_json(llm, [{"role": "user", "content": "q"}], validate=_validate_suf,
                  fallback={"sufficient": False}, schema_hint='{"sufficient": bool}')
    assert r.ok and r.attempts == 2 and r.value["missing"] == "old job"
    retry_msgs = llm.calls[1]["messages"]
    assert retry_msgs[-1]["role"] == "user" and '{"sufficient": bool}' in retry_msgs[-1]["content"]


def test_chat_json_falls_back_after_two_failures():
    llm = FakeLLM(["nope", '{"wrong": 1}'])
    r = chat_json(llm, [{"role": "user", "content": "q"}], validate=_validate_suf,
                  fallback={"sufficient": False, "missing": ""}, schema_hint="{}")
    assert not r.ok and r.value == {"sufficient": False, "missing": ""}
    assert len(llm.calls) == 2


def test_chat_json_provider_error_then_fallback():
    llm = FakeLLM([LLMError("HTTP 500"), LLMError("HTTP 500")])
    r = chat_json(llm, [{"role": "user", "content": "q"}], fallback=[], schema_hint="[]")
    assert not r.ok and r.value == [] and "LLMError" in r.error


# --------------------------------------------------------------------- cache
def test_cached_llm_hits_cache_and_meters(db):
    inner = FakeLLM(["hello"])
    llm = CachedLLM(inner, db)
    with meter.metered() as m:
        a = llm.chat([{"role": "user", "content": "hi"}])
        b = llm.chat([{"role": "user", "content": "hi"}])  # served from cache
    assert a.text == b.text == "hello"
    assert not a.cached and b.cached
    assert len(inner.calls) == 1
    s = m.summary()
    assert s["llm_calls"] == 1 and s["cached_calls"] == 1 and s["total_calls"] == 2


def test_cache_key_depends_on_params(db):
    inner = FakeLLM(["a", "b"])
    llm = CachedLLM(inner, db)
    llm.chat([{"role": "user", "content": "x"}], temperature=0.0)
    llm.chat([{"role": "user", "content": "x"}], temperature=0.0, json_mode=True)
    assert len(inner.calls) == 2


def test_cached_embedder_only_sends_missing(db):
    inner = FakeEmbed()
    emb = CachedEmbedder(inner, db)
    v1 = emb.embed(["aa", "bbb"])
    v2 = emb.embed(["bbb", "c"])
    assert inner.sent == [["aa", "bbb"], ["c"]]
    assert np.allclose(v1[1], v2[0]) and v2.shape == (2, 3)


# ----------------------------------------------------------------- judge_log
def test_judge_json_logs_every_call(db):
    llm = CachedLLM(FakeLLM(['["Health"]']), db)
    msgs = [{"role": "user", "content": "categories?"}]
    r = judge_json(llm, db, prompt_name="P_sel", messages=msgs,
                   inputs={"query": "what to cook?", "categories": ["Health", "Work"]},
                   validate=lambda x: x if isinstance(x, list) else (_ for _ in ()).throw(ValueError()),
                   fallback=[], schema_hint="[...]", run_id="t1")
    assert r.value == ["Health"]
    row = db.query_one("SELECT * FROM judge_log")
    assert row["prompt_name"] == "P_sel" and row["parse_ok"] == 1 and row["run_id"] == "t1"
    assert json.loads(row["input_json"])["query"] == "what to cook?"
    assert json.loads(row["output_json"]) == ["Health"] and row["model"] == "fake-1"


def test_judge_json_rejects_unknown_prompt(db):
    with pytest.raises(ValueError):
        judge_json(FakeLLM([]), db, prompt_name="P_r", messages=[], inputs={},
                   validate=lambda x: x, fallback=None, schema_hint="")


# ------------------------------------------------------------- misc helpers
def test_cosine():
    assert cosine(np.array([1.0, 0]), np.array([1.0, 0])) == pytest.approx(1.0)
    assert cosine(np.array([1.0, 0]), np.array([0, 1.0])) == pytest.approx(0.0)
    assert cosine(np.zeros(2), np.array([1.0, 0])) == 0.0


def test_rate_limiter_blocks_after_rpm():
    t = [0.0]
    slept = []

    def sleep(d):
        slept.append(d)
        t[0] += d

    lim = RateLimiter(2, clock=lambda: t[0], sleep=sleep)
    assert lim.acquire() == 0 and lim.acquire() == 0
    waited = lim.acquire()  # third call in the same minute must wait ~60s
    assert waited == pytest.approx(60.05) and len(slept) == 1


def test_resolve_model():
    live = ["a", "b", "c"]
    assert resolve_model("", live, ["x", "b"], "chat") == "b"
    assert resolve_model("", live, [], "chat") == "a"
    assert resolve_model("c", live, ["b"], "chat") == "c"
    with pytest.raises(ModelNotAvailable):
        resolve_model("zzz", live, [], "chat")


def test_chat_result_defaults():
    r = ChatResult(text="x", provider="p", model="m")
    assert r.prompt_tokens == 0 and not r.cached


def test_rate_limiter_tpm_window():
    t = [0.0]

    def sleep(d):
        t[0] += d

    lim = RateLimiter(0, tpm=1000, clock=lambda: t[0], sleep=sleep)
    assert lim.acquire(600) == 0
    assert lim.acquire(600) == pytest.approx(60.05)   # 1200 > 1000 -> wait for window
    assert lim.acquire(5000) == pytest.approx(60.05)  # oversized request runs once window is empty


def test_cache_key_includes_cache_tag(db):
    a, b = FakeLLM(["x"]), FakeLLM(["y"])
    b.cache_tag = '{"reasoning_effort": "low"}'
    CachedLLM(a, db).chat([{"role": "user", "content": "same"}])
    r = CachedLLM(b, db).chat([{"role": "user", "content": "same"}])
    assert r.text == "y" and not r.cached


# ------------------------------------------------------------ daily quota
def _daily_429_then_ok(n_fail):
    import httpx
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] <= n_fail:
            return httpx.Response(429, headers={"retry-after": "0"}, json={"error": {"message":
                "Rate limit reached for model `m` on tokens per day (TPD): Limit 200000"}})
        return httpx.Response(200, json={"ok": True})
    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_daily_quota_fails_fast_by_default(monkeypatch):
    from app.llm import retry
    monkeypatch.setattr(retry.time, "sleep", lambda s: None)
    retry.set_quota_wait(0)
    client, calls = _daily_429_then_ok(1)
    with pytest.raises(LLMError) as ei:
        retry.request_with_retry(client, "GET", "http://x", limiter=None)
    assert ei.value.daily and ei.value.status == 429 and calls["n"] == 1


def test_daily_quota_waits_in_batch_mode_without_using_retries(monkeypatch):
    from app.llm import retry
    monkeypatch.setattr(retry.time, "sleep", lambda s: None)
    retry.set_quota_wait(3600)
    try:
        client, calls = _daily_429_then_ok(6)  # more than max_retries=4
        r = retry.request_with_retry(client, "GET", "http://x", limiter=None, max_retries=4)
        assert r.status_code == 200 and calls["n"] == 7
    finally:
        retry.set_quota_wait(0)
