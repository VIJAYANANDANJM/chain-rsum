"""Google Gemini (AI Studio, v1beta REST). Payload formats reused from Test_Purpose/.

The API key is sent in the `x-goog-api-key` header rather than the URL query string,
so it never appears in URLs, logs or exception messages.
"""
from __future__ import annotations

import time

import httpx
import numpy as np

from .base import ChatResult, LLMError, Message
from .retry import RateLimiter, estimate_tokens, request_with_retry

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

# Chat-capable listings that are not text chat models (image, audio, TTS, agents ...).
_NON_CHAT = ("tts", "image", "banana", "lyria", "robotics", "computer-use", "transcribe",
             "live", "native-audio", "deep-research", "antigravity", "omni", "aqa", "genie")


def is_text_chat_model(model_id: str) -> bool:
    m = model_id.lower()
    return not any(x in m for x in _NON_CHAT)


class _GeminiBase:
    provider = "gemini"

    def __init__(self, api_key: str, model: str, *, limiter: RateLimiter | None = None,
                 timeout_s: float = 60.0, max_retries: int = 4):
        if not api_key:
            raise ValueError("GOOGLE_API_KEY is not set")
        self.model = model
        self._limiter = limiter
        self._max_retries = max_retries
        self._http = httpx.Client(
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            timeout=timeout_s,
        )

    def _list(self) -> list[dict]:
        out, token = [], None
        while True:
            params = {"pageSize": 200}
            if token:
                params["pageToken"] = token
            resp = request_with_retry(self._http, "GET", f"{GEMINI_BASE_URL}/models",
                                      params=params, limiter=None, max_retries=1)
            body = resp.json()
            out.extend(body.get("models", []))
            token = body.get("nextPageToken")
            if not token:
                return out


class GeminiClient(_GeminiBase):
    """Chat via models/{model}:generateContent."""

    def list_models(self) -> list[str]:
        return sorted(
            m["name"].removeprefix("models/") for m in self._list()
            if "generateContent" in m.get("supportedGenerationMethods", [])
            and is_text_chat_model(m["name"])
        )

    def chat(self, messages: list[Message], temperature: float = 0.0,
             json_mode: bool = False, max_tokens: int | None = None) -> ChatResult:
        system_parts, contents = [], []
        for m in messages:
            if m["role"] == "system":
                system_parts.append({"text": m["content"]})
            else:
                role = "user" if m["role"] == "user" else "model"
                contents.append({"role": role, "parts": [{"text": m["content"]}]})

        gen_cfg: dict = {"temperature": temperature}
        if max_tokens:
            gen_cfg["maxOutputTokens"] = max_tokens
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload: dict = {"contents": contents, "generationConfig": gen_cfg}
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        t0 = time.perf_counter()
        resp = request_with_retry(self._http, "POST",
                                  f"{GEMINI_BASE_URL}/models/{self.model}:generateContent",
                                  json=payload, limiter=self._limiter,
                                  max_retries=self._max_retries,
                                  tokens=estimate_tokens(messages, max_tokens))
        latency = time.perf_counter() - t0
        data = resp.json()

        cands = data.get("candidates") or []
        if not cands:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise LLMError(f"gemini: empty response ({reason})")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if not text.strip():
            raise LLMError(f"gemini: empty text (finishReason={cands[0].get('finishReason')})")

        usage = data.get("usageMetadata") or {}
        return ChatResult(
            text=text.strip(), provider=self.provider,
            model=data.get("modelVersion", self.model),
            prompt_tokens=int(usage.get("promptTokenCount") or 0),
            completion_tokens=int(usage.get("candidatesTokenCount") or 0)
            + int(usage.get("thoughtsTokenCount") or 0),
            latency_s=latency, raw=data,
        )


class GeminiEmbedClient(_GeminiBase):
    """Embeddings via models/{model}:batchEmbedContents (one HTTP call per 100 texts)."""

    BATCH = 100

    def list_models(self) -> list[str]:
        return sorted(
            m["name"].removeprefix("models/") for m in self._list()
            if "embedContent" in m.get("supportedGenerationMethods", [])
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            chunk = texts[i:i + self.BATCH]
            payload = {"requests": [
                {"model": f"models/{self.model}", "content": {"parts": [{"text": t}]}}
                for t in chunk
            ]}
            resp = request_with_retry(self._http, "POST",
                                      f"{GEMINI_BASE_URL}/models/{self.model}:batchEmbedContents",
                                      json=payload, limiter=self._limiter,
                                      max_retries=self._max_retries)
            vectors.extend(e["values"] for e in resp.json()["embeddings"])
        return np.asarray(vectors, dtype=np.float32)
