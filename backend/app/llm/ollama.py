"""Local Ollama server via its OpenAI-compatible endpoint (optional, offline use)."""
from __future__ import annotations

from .openai_compat import OpenAICompatClient


class OllamaClient(OpenAICompatClient):
    provider = "ollama"

    def __init__(self, base_url: str, model: str, **kw):
        super().__init__(base_url, "", model, **kw)
