"""Model registry for the model picker and for building LLM clients per request.

- Lists each configured provider's live chat models, cached for `model_list_ttl_s`
  (so a chat message never triggers a model-list call).
- Pools one CachedLLM per (provider, model).
- Remembers models that failed at use time: "unavailable" (e.g. Gemini lists models
  that 404 for new accounts) or "quota" (daily limit reached), shown in the picker.
"""
from __future__ import annotations

import threading
import time

from ..config import Settings
from ..db import Database
from ..llm.base import LLMError
from ..llm.cache import CachedLLM
from ..llm.factory import CHAT_PREFERENCES, _raw_chat_client, make_llm

LABELS = {"groq": "Groq", "gemini": "Google Gemini", "ollama": "Ollama (local)",
          "openai_compat": "OpenAI-compatible"}
QUOTA_COOLDOWN_S = 3600
UNAVAILABLE_COOLDOWN_S = 6 * 3600


class ModelRegistry:
    def __init__(self, settings: Settings, db: Database):
        self.s = settings
        self.db = db
        self._lists: dict[str, tuple[float, list[str], str | None]] = {}
        self._pool: dict[tuple[str, str], CachedLLM] = {}
        self._flags: dict[tuple[str, str], tuple[str, float, str]] = {}  # status, until, note
        self._lock = threading.Lock()

    # ------------------------------------------------------------ providers
    def providers(self) -> list[str]:
        s, out = self.s, []
        if s.groq_api_key.get_secret_value():
            out.append("groq")
        if s.google_api_key.get_secret_value():
            out.append("gemini")
        if s.openai_compat_base_url:
            out.append("openai_compat")
        if s.ollama_enabled:
            out.append("ollama")
        return out

    def models(self, provider: str, refresh: bool = False) -> tuple[list[str], str | None]:
        """(model ids, error) for one provider, from cache when fresh."""
        now = time.time()
        with self._lock:
            hit = self._lists.get(provider)
        if hit and not refresh and now - hit[0] < self.s.model_list_ttl_s:
            return hit[1], hit[2]
        try:
            models, err = _raw_chat_client(provider, "?", self.s).list_models(), None
        except (LLMError, ValueError, OSError) as e:
            models, err = (hit[1] if hit else []), f"could not list models: {e}"
        with self._lock:
            self._lists[provider] = (now, models, err)
        return models, err

    def default(self) -> dict:
        """Default provider/model: .env choice if available, else the preference hints."""
        provs = self.providers()
        if not provs:
            return {"provider": None, "model": None}
        p = self.s.llm_provider if self.s.llm_provider in provs else provs[0]
        models, _ = self.models(p)
        if self.s.llm_model and self.s.llm_model in models:
            return {"provider": p, "model": self.s.llm_model}
        for m in CHAT_PREFERENCES.get(p, []):
            if m in models:
                return {"provider": p, "model": m}
        return {"provider": p, "model": models[0] if models else None}

    def catalogue(self) -> dict:
        """Everything the model picker needs."""
        out = []
        for p in self.providers():
            models, err = self.models(p)
            out.append({"id": p, "label": LABELS.get(p, p), "error": err,
                        "models": [{"id": m, **self.status(p, m)} for m in models]})
        return {"providers": out, "default": self.default()}

    # --------------------------------------------------------------- status
    def status(self, provider: str, model: str) -> dict:
        with self._lock:
            f = self._flags.get((provider, model))
        if f and f[1] > time.time():
            return {"status": f[0], "note": f[2]}
        return {"status": "ok", "note": ""}

    def mark(self, provider: str, model: str, err: LLMError) -> str | None:
        """Record a use-time failure; returns the status set (or None if transient)."""
        if err.daily:
            status, ttl, note = "quota", QUOTA_COOLDOWN_S, "daily limit reached"
        elif err.status in (400, 404) and "model" in str(err).lower():
            status, ttl, note = "unavailable", UNAVAILABLE_COOLDOWN_S, str(err)[:160]
        else:
            return None
        with self._lock:
            self._flags[(provider, model)] = (status, time.time() + ttl, note)
        return status

    # --------------------------------------------------------------- clients
    def get(self, provider: str | None, model: str | None) -> CachedLLM:
        """Pooled client. Raises ValueError for unknown providers/models."""
        if not provider or not model:
            d = self.default()
            provider, model = provider or d["provider"], model or d["model"]
        if provider not in self.providers():
            raise ValueError(f"provider {provider!r} is not configured")
        models, _ = self.models(provider)
        if models and model not in models:
            raise ValueError(f"model {model!r} is not offered by {provider}")
        key = (provider, model)
        with self._lock:
            llm = self._pool.get(key)
            if llm is None:
                llm = self._pool[key] = make_llm(provider, model, settings=self.s, db=self.db,
                                                 verify=False)
        return llm
