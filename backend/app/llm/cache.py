"""Response caches (SQLite) wrapped around any LLMClient / EmbedClient.

Same (provider, model, messages, temperature, json_mode, max_tokens) -> same answer
from the `llm_cache` table. This saves free-tier quota, makes runs reproducible and
lets the demo "Replay" mode survive rate limits. Embeddings are cached per text.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
from contextlib import contextmanager
from typing import Iterator

import numpy as np

from ..db import Database
from . import meter
from .base import ChatResult, EmbedClient, LLMClient, LLMError, Message


REPLAY_MISS = ("Cached replay is on and this answer is not in the cache yet. "
               "Turn Cached replay off to call the model.")
_replay_only: contextvars.ContextVar[bool] = contextvars.ContextVar("replay_only", default=False)


@contextmanager
def replay_only(on: bool = True):
    """Within this block, chat calls are answered only from the cache ("Cached replay"):
    a cache miss raises LLMError instead of calling the provider. Set it in the thread
    that makes the calls (contextvars are not inherited by new threads)."""
    token = _replay_only.set(on)
    try:
        yield
    finally:
        _replay_only.reset(token)


def _hash(*parts) -> str:
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CachedLLM:
    """Caching + metering wrapper. Exposes the same interface as LLMClient."""

    def __init__(self, inner: LLMClient, db: Database | None, enabled: bool = True):
        self.inner = inner
        self.db = db
        self.enabled = enabled and db is not None

    @property
    def provider(self) -> str:
        return self.inner.provider

    @property
    def model(self) -> str:
        return self.inner.model

    def list_models(self) -> list[str]:
        return self.inner.list_models()

    def chat(self, messages: list[Message], temperature: float = 0.0,
             json_mode: bool = False, max_tokens: int | None = None,
             purpose: str = "", use_cache: bool = True) -> ChatResult:
        key = _hash(self.provider, self.model, getattr(self.inner, "cache_tag", ""),
                    messages, temperature, json_mode, max_tokens)
        if self.enabled and use_cache:
            row = self.db.query_one(
                "SELECT response, prompt_tokens, completion_tokens FROM llm_cache WHERE key=?",
                (key,))
            if row is not None:
                r = ChatResult(text=row["response"], provider=self.provider, model=self.model,
                               prompt_tokens=row["prompt_tokens"] or 0,
                               completion_tokens=row["completion_tokens"] or 0, cached=True)
                meter.record_chat(r, purpose)
                return r

        if _replay_only.get():
            raise LLMError(REPLAY_MISS)
        r = self.inner.chat(messages, temperature=temperature, json_mode=json_mode,
                            max_tokens=max_tokens)
        meter.record_chat(r, purpose)
        if self.enabled and r.text:
            self.db.execute(
                "INSERT OR REPLACE INTO llm_cache(key, provider, model, response, "
                "prompt_tokens, completion_tokens) VALUES (?,?,?,?,?,?)",
                (key, self.provider, self.model, r.text, r.prompt_tokens, r.completion_tokens))
        return r


    def chat_stream(self, messages: list[Message], temperature: float = 0.0,
                    max_tokens: int | None = None, purpose: str = "",
                    use_cache: bool = True) -> Iterator[str | ChatResult]:
        """Streaming variant of chat(): yields text chunks, then a final ChatResult.

        A cached answer is yielded as one chunk. Clients without streaming fall back to
        chat(). The completed text is stored in the same cache entry chat() would use.
        """
        key = _hash(self.provider, self.model, getattr(self.inner, "cache_tag", ""),
                    messages, temperature, False, max_tokens)
        if self.enabled and use_cache:
            row = self.db.query_one(
                "SELECT response, prompt_tokens, completion_tokens FROM llm_cache WHERE key=?",
                (key,))
            if row is not None:
                r = ChatResult(text=row["response"], provider=self.provider, model=self.model,
                               prompt_tokens=row["prompt_tokens"] or 0,
                               completion_tokens=row["completion_tokens"] or 0, cached=True)
                meter.record_chat(r, purpose)
                yield r.text
                yield r
                return
        if _replay_only.get():
            raise LLMError(REPLAY_MISS)
        if not hasattr(self.inner, "chat_stream"):
            r = self.inner.chat(messages, temperature=temperature, max_tokens=max_tokens)
            items = [r.text, r]
        else:
            items = self.inner.chat_stream(messages, temperature=temperature, max_tokens=max_tokens)
        for item in items:
            if isinstance(item, ChatResult):
                meter.record_chat(item, purpose)
                if self.enabled and item.text:
                    self.db.execute(
                        "INSERT OR REPLACE INTO llm_cache(key, provider, model, response, "
                        "prompt_tokens, completion_tokens) VALUES (?,?,?,?,?,?)",
                        (key, self.provider, self.model, item.text, item.prompt_tokens,
                         item.completion_tokens))
            yield item


class CachedEmbedder:
    """Caches each text's vector; only uncached texts are sent to the provider."""

    def __init__(self, inner: EmbedClient, db: Database | None, enabled: bool = True):
        self.inner = inner
        self.db = db
        self.enabled = enabled and db is not None

    @property
    def provider(self) -> str:
        return self.inner.provider

    @property
    def model(self) -> str:
        return self.inner.model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        keys = [_hash(self.provider, self.model, t) for t in texts]
        found: dict[int, np.ndarray] = {}
        if self.enabled:
            for i, k in enumerate(keys):
                row = self.db.query_one("SELECT vector FROM embed_cache WHERE key=?", (k,))
                if row is not None:
                    found[i] = np.frombuffer(row["vector"], dtype=np.float32)
        missing = [i for i in range(len(texts)) if i not in found]
        if missing:
            vecs = self.inner.embed([texts[i] for i in missing])
            for i, v in zip(missing, vecs):
                v = np.asarray(v, dtype=np.float32)
                found[i] = v
                if self.enabled:
                    self.db.execute(
                        "INSERT OR REPLACE INTO embed_cache(key, model, dim, vector) VALUES (?,?,?,?)",
                        (keys[i], self.model, int(v.shape[0]), v.tobytes()))
        meter.record_embed(len(texts), sent=bool(missing))
        return np.stack([found[i] for i in range(len(texts))])

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
