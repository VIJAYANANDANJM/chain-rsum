from __future__ import annotations

import numpy as np
import pytest

from app.db import Database
from app.llm.base import ChatResult, LLMError


class FakeLLM:
    """Scripted chat client: returns queued replies (str) or raises queued errors."""

    provider = "fake"
    model = "fake-1"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def list_models(self):
        return [self.model]

    def chat(self, messages, temperature=0.0, json_mode=False, max_tokens=None, purpose=""):
        self.calls.append({"messages": messages, "json_mode": json_mode})
        nxt = self.replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return ChatResult(text=nxt, provider=self.provider, model=self.model,
                          prompt_tokens=10, completion_tokens=5, latency_s=0.01)


class FakeEmbed:
    provider = "fake"
    model = "fake-emb"

    def __init__(self):
        self.sent: list[list[str]] = []

    def embed(self, texts):
        self.sent.append(list(texts))
        return np.asarray([[len(t), 1.0, 0.0] for t in texts], dtype=np.float32)


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "test.db")


@pytest.fixture
def fake_llm_cls():
    return FakeLLM


@pytest.fixture
def llm_error():
    return LLMError
