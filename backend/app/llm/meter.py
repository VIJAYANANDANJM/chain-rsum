"""Token / call / latency accounting.

Usage:
    with metered() as m:            # e.g. around one query or one eval dialog
        engine.read(...)
    m.summary()  -> {"llm_calls": 5, "cached_calls": 2, "prompt_tokens": ..., ...}

Scopes nest: a call is recorded in every active scope (query inside a run inside
the process-wide GLOBAL meter). Uses contextvars, so it is per-thread / per-task.
"""
from __future__ import annotations

import contextvars
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field

from .base import ChatResult


@dataclass
class Meter:
    llm_calls: int = 0          # calls actually sent to a provider
    cached_calls: int = 0       # calls answered from llm_cache
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    embed_calls: int = 0
    embed_texts: int = 0
    by_purpose: Counter = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record_chat(self, r: ChatResult, purpose: str = "") -> None:
        with self._lock:
            if r.cached:
                self.cached_calls += 1
            else:
                self.llm_calls += 1
                self.latency_s += r.latency_s
            self.prompt_tokens += r.prompt_tokens
            self.completion_tokens += r.completion_tokens
            if purpose:
                self.by_purpose[purpose] += 1

    def record_embed(self, n_texts: int, sent: bool) -> None:
        with self._lock:
            self.embed_texts += n_texts
            if sent:
                self.embed_calls += 1

    def summary(self) -> dict:
        return {
            "llm_calls": self.llm_calls,
            "cached_calls": self.cached_calls,
            "total_calls": self.llm_calls + self.cached_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_s": round(self.latency_s, 3),
            "embed_calls": self.embed_calls,
            "embed_texts": self.embed_texts,
            "by_purpose": dict(self.by_purpose),
        }


GLOBAL = Meter()
_active: contextvars.ContextVar[tuple[Meter, ...]] = contextvars.ContextVar("meters", default=())


@contextmanager
def metered():
    m = Meter()
    token = _active.set(_active.get() + (m,))
    try:
        yield m
    finally:
        _active.reset(token)


def record_chat(r: ChatResult, purpose: str = "") -> None:
    GLOBAL.record_chat(r, purpose)
    for m in _active.get():
        m.record_chat(r, purpose)


def record_embed(n_texts: int, sent: bool) -> None:
    GLOBAL.record_embed(n_texts, sent)
    for m in _active.get():
        m.record_embed(n_texts, sent)
