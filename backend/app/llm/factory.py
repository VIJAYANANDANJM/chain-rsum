"""Build cached, rate-limited clients from settings.

Model names are never assumed to exist: an explicit LLM_MODEL / EMBED_MODEL is
checked against the provider's live model list, and an empty one is resolved from
the live list using the preference hints below (first live match wins).
"""
from __future__ import annotations

import logging

from ..config import Settings, get_settings
from ..db import Database, get_db
from .cache import CachedEmbedder, CachedLLM
from .gemini import GeminiClient, GeminiEmbedClient
from .groq import GroqClient
from .local_embed import LocalEmbedClient
from .ollama import OllamaClient
from .openai_compat import OpenAICompatClient
from .retry import limiter_for

log = logging.getLogger(__name__)

# Ordered hints only; each is used only if it appears in the live listing.
CHAT_PREFERENCES = {
    "groq": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b",
             "llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
    # Note: Gemini lists some models (e.g. gemini-2.5-*) that return 404 "no longer
    # available to new users"; a listing alone does not prove a model is usable.
    "gemini": ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite",
               "gemini-flash-latest"],
}
EMBED_PREFERENCES = {"gemini": ["gemini-embedding-001", "gemini-embedding-2"]}

PROVIDERS = ("groq", "gemini", "ollama", "openai_compat")


class ModelNotAvailable(ValueError):
    pass


def resolve_model(requested: str, live: list[str], prefs: list[str], kind: str) -> str:
    if requested:
        if live and requested not in live:
            raise ModelNotAvailable(
                f"{kind} model {requested!r} is not in the provider's live list. "
                f"Available: {', '.join(live[:15])}{' ...' if len(live) > 15 else ''}")
        return requested
    for p in prefs:
        if p in live:
            return p
    if live:
        return live[0]
    raise ModelNotAvailable(f"no {kind} model configured and the live list is empty")


def _limits(provider: str, s: Settings) -> tuple[int, int]:
    return {
        "groq": (s.groq_rpm, s.groq_tpm),
        "gemini": (s.gemini_rpm, s.gemini_tpm),
        "ollama": (s.ollama_rpm, 0),
        "openai_compat": (s.openai_compat_rpm, s.openai_compat_tpm),
    }.get(provider, (0, 0))


def _attach_limiter(client, provider: str, s: Settings) -> None:
    """Free-tier limits are per model, so limiters are keyed by provider/model."""
    rpm, tpm = _limits(provider, s)
    client._limiter = limiter_for(f"{provider}/{client.model}", rpm, tpm)


def _raw_chat_client(provider: str, model: str, s: Settings):
    kw = dict(timeout_s=s.request_timeout_s, max_retries=s.max_retries)
    extra = {"reasoning_effort": s.llm_reasoning_effort} if s.llm_reasoning_effort else None
    if provider == "groq":
        return GroqClient(s.groq_api_key.get_secret_value(), model, extra_params=extra, **kw)
    if provider == "gemini":
        return GeminiClient(s.google_api_key.get_secret_value(), model, **kw)
    if provider == "ollama":
        return OllamaClient(s.ollama_base_url, model, **kw)
    if provider == "openai_compat":
        return OpenAICompatClient(s.openai_compat_base_url,
                                  s.openai_compat_api_key.get_secret_value(), model,
                                  extra_params=extra, **kw)
    raise ValueError(f"unknown LLM provider {provider!r}; expected one of {PROVIDERS}")


def make_llm(provider: str | None = None, model: str | None = None, *,
             settings: Settings | None = None, db: Database | None = None,
             verify: bool = True) -> CachedLLM:
    """Return a cached LLM client. `verify=False` skips the live-list check
    (useful offline when the model id is known and responses are cached)."""
    s = settings or get_settings()
    provider = (provider or s.llm_provider).lower()
    requested = model if model is not None else s.llm_model
    client = _raw_chat_client(provider, requested or "?", s)
    if verify or not requested:
        live = client.list_models()
        client.model = resolve_model(requested, live, CHAT_PREFERENCES.get(provider, []), "chat")
    _attach_limiter(client, provider, s)
    return CachedLLM(client, db if db is not None else get_db(), enabled=s.llm_cache)


def make_embedder(provider: str | None = None, model: str | None = None, *,
                  settings: Settings | None = None, db: Database | None = None,
                  verify: bool = True) -> CachedEmbedder:
    s = settings or get_settings()
    provider = (provider or s.embed_provider).lower()
    requested = model if model is not None else s.embed_model
    if provider == "local":
        client = LocalEmbedClient(requested)
    elif provider == "gemini":
        client = GeminiEmbedClient(s.google_api_key.get_secret_value(), requested or "?",
                                   timeout_s=s.request_timeout_s, max_retries=s.max_retries)
        if verify or not requested:
            client.model = resolve_model(requested, client.list_models(),
                                         EMBED_PREFERENCES["gemini"], "embedding")
        _attach_limiter(client, "gemini", s)
    elif provider in ("ollama", "openai_compat"):
        if not requested:
            raise ModelNotAvailable(f"EMBED_MODEL must be set for {provider}")
        client = _raw_chat_client(provider, requested, s)  # same class exposes .embed()
        _attach_limiter(client, provider, s)
    else:
        raise ValueError(f"unknown embedding provider {provider!r}")
    return CachedEmbedder(client, db if db is not None else get_db(), enabled=s.llm_cache)
