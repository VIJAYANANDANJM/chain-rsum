"""Client for any OpenAI-compatible /chat/completions + /embeddings API.

Groq and Ollama are thin subclasses (see groq.py, ollama.py). A paid OpenAI key
or vLLM / LM Studio server also works through this class unchanged.
"""
from __future__ import annotations

import json
import time

import httpx
import numpy as np

from .base import ChatResult, LLMError, Message
from .retry import RateLimiter, estimate_tokens, request_with_retry


class OpenAICompatClient:
    provider = "openai_compat"

    def __init__(self, base_url: str, api_key: str, model: str, *,
                 limiter: RateLimiter | None = None, timeout_s: float = 60.0,
                 max_retries: int = 4, extra_params: dict | None = None):
        if not base_url:
            raise ValueError(f"{self.provider}: base_url is not configured")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._limiter = limiter
        self._max_retries = max_retries
        # Provider-specific request fields, e.g. {"reasoning_effort": "low"}.
        self.extra_params = dict(extra_params or {})
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.Client(headers=headers, timeout=timeout_s)

    # ------------------------------------------------------------------ chat
    def _prepare_messages(self, messages: list[Message], json_mode: bool) -> list[Message]:
        if not json_mode:
            return messages
        # OpenAI-style JSON mode requires the word "json" somewhere in the prompt.
        if any("json" in str(m.get("content", "")).lower() for m in messages):
            return messages
        return [{"role": "system", "content": "Respond with valid JSON only."}, *messages]

    def chat(self, messages: list[Message], temperature: float = 0.0,
             json_mode: bool = False, max_tokens: int | None = None) -> ChatResult:
        payload: dict = {
            "model": self.model,
            "messages": self._prepare_messages(messages, json_mode),
            "temperature": temperature,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        payload.update(self.extra_params)

        t0 = time.perf_counter()
        resp = request_with_retry(self._http, "POST", f"{self.base_url}/chat/completions",
                                  json=payload, limiter=self._limiter,
                                  max_retries=self._max_retries,
                                  tokens=estimate_tokens(payload["messages"], max_tokens))
        latency = time.perf_counter() - t0
        data = resp.json()
        try:
            text = data["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError):
            raise LLMError(f"{self.provider}: unexpected response shape") from None
        usage = data.get("usage") or {}
        return ChatResult(
            text=text.strip(), provider=self.provider, model=data.get("model", self.model),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_s=latency, raw=data,
        )

    @property
    def cache_tag(self) -> str:
        """Extra request settings that change outputs; part of the cache key."""
        return json.dumps(self.extra_params, sort_keys=True) if self.extra_params else ""

    # ---------------------------------------------------------------- models
    def list_models(self) -> list[str]:
        resp = request_with_retry(self._http, "GET", f"{self.base_url}/models",
                                  limiter=None, max_retries=1)
        items = resp.json().get("data", [])
        return sorted(m["id"] for m in items if m.get("active", True))

    # ------------------------------------------------------------ embeddings
    def embed(self, texts: list[str]) -> np.ndarray:
        resp = request_with_retry(self._http, "POST", f"{self.base_url}/embeddings",
                                  json={"model": self.model, "input": texts},
                                  limiter=self._limiter, max_retries=self._max_retries)
        rows = sorted(resp.json()["data"], key=lambda r: r["index"])
        return np.asarray([r["embedding"] for r in rows], dtype=np.float32)
