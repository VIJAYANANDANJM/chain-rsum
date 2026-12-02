"""Streaming replies: SSE parsing, cache behaviour, engine respond_stream. No network."""
from __future__ import annotations

import json

import httpx
import pytest

from app.dialogue import USER, Turn
from app.engines import RsumEngine
from app.engines.base import Reply
from app.llm import retry
from app.llm.base import ChatResult, LLMError
from app.llm.cache import CachedLLM
from app.llm.gemini import GeminiClient
from app.llm.openai_compat import OpenAICompatClient
from tests.conftest import FakeLLM


def sse(*objs, done=True) -> bytes:
    lines = [f"data: {json.dumps(o)}\n\n" for o in objs]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


def oa_client(handler) -> OpenAICompatClient:
    c = OpenAICompatClient("http://x/v1", "k", "m", max_retries=2)
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def collect(items):
    chunks = [i for i in items if isinstance(i, str)]
    finals = [i for i in items if not isinstance(i, str)]
    return chunks, finals


def test_openai_compat_stream_parses_chunks_and_groq_usage():
    body = sse({"model": "m", "choices": [{"delta": {"content": "Hel"}}]},
               {"choices": [{"delta": {"content": "lo"}}]},
               {"choices": [{"delta": {}}], "x_groq": {"usage": {"prompt_tokens": 7,
                                                                  "completion_tokens": 2}}})
    seen = {}

    def handler(req):
        seen["payload"] = json.loads(req.content)
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    chunks, finals = collect(list(oa_client(handler).chat_stream([{"role": "user", "content": "hi"}])))
    assert chunks == ["Hel", "lo"] and seen["payload"]["stream"] is True
    assert finals[0].text == "Hello" and finals[0].prompt_tokens == 7 and finals[0].completion_tokens == 2


def test_stream_retries_before_first_chunk(monkeypatch):
    monkeypatch.setattr(retry.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(200, content=sse({"choices": [{"delta": {"content": "ok"}}]}))

    chunks, finals = collect(list(oa_client(handler).chat_stream([{"role": "user", "content": "x"}])))
    assert chunks == ["ok"] and calls["n"] == 2


def test_stream_daily_quota_raises_immediately():
    def handler(req):
        return httpx.Response(429, json={"error": {"message": "limit on tokens per day (TPD)"}})

    with pytest.raises(LLMError) as ei:
        list(oa_client(handler).chat_stream([{"role": "user", "content": "x"}]))
    assert ei.value.daily


def test_gemini_stream_uses_alt_sse_and_skips_thoughts():
    body = sse({"candidates": [{"content": {"parts": [{"text": "think", "thought": True},
                                                       {"text": "Hi "}]}}]},
               {"candidates": [{"content": {"parts": [{"text": "there"}]}}],
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2}}, done=False)
    seen = {}

    def handler(req):
        seen["url"] = str(req.url)
        return httpx.Response(200, content=body)

    g = GeminiClient("k", "gem")
    g._http = httpx.Client(transport=httpx.MockTransport(handler))
    chunks, finals = collect(list(g.chat_stream([{"role": "user", "content": "x"}])))
    assert "streamGenerateContent" in seen["url"] and "alt=sse" in seen["url"]
    assert chunks == ["Hi ", "there"] and finals[0].text == "Hi there" and finals[0].prompt_tokens == 3


class StreamingFake(FakeLLM):
    def chat_stream(self, messages, temperature=0.0, max_tokens=None):
        self.calls.append({"messages": messages, "stream": True})
        text = self.replies.pop(0)
        for i in range(0, len(text), 5):
            yield text[i:i + 5]
        yield ChatResult(text=text, provider=self.provider, model=self.model,
                         prompt_tokens=10, completion_tokens=5)


def test_cached_stream_stores_and_replays(db):
    inner = StreamingFake(["Hello streaming world"])
    llm = CachedLLM(inner, db)
    msgs = [{"role": "user", "content": "q"}]
    first, f1 = collect(list(llm.chat_stream(msgs, purpose="P_r")))
    second, f2 = collect(list(llm.chat_stream(msgs, purpose="P_r")))
    assert "".join(first) == "Hello streaming world" and len(first) > 1
    assert second == ["Hello streaming world"] and f2[0].cached and not f1[0].cached
    assert len(inner.calls) == 1
    # chat() reuses the same cache entry
    assert llm.chat(msgs).text == "Hello streaming world" and len(inner.calls) == 1


def test_stream_falls_back_to_chat_for_non_streaming_clients(db):
    llm = CachedLLM(FakeLLM(["plain"]), db)
    chunks, finals = collect(list(llm.chat_stream([{"role": "user", "content": "x"}])))
    assert chunks == ["plain"] and finals[0].text == "plain"


def test_engine_respond_stream_strips_label_and_ends_with_reply():
    inner = StreamingFake(["MEM", "Assistant: You were an analyst at the bank, before that promotion."])
    eng = RsumEngine(CachedLLM(inner, db=None))
    eng.write(__import__("app.presets", fromlist=["HEALTH_WORK"]).HEALTH_WORK["sessions"][0])
    items = list(eng.respond_stream([Turn(USER, "What was my job?")]))
    chunks = [i for i in items if isinstance(i, str)]
    reply = items[-1]
    assert isinstance(reply, Reply)
    assert "".join(chunks) == reply.text == "You were an analyst at the bank, before that promotion."
    assert reply.usage["total_calls"] == 1
    assert any(e["type"] == "response" for e in reply.trace)
