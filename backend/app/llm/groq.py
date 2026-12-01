"""Groq Cloud (OpenAI-compatible). Request format reused from Test_Purpose/chat_app.py."""
from __future__ import annotations

from .openai_compat import OpenAICompatClient

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Substrings of model ids that are not general chat models (audio, TTS, guard).
_NON_CHAT = ("whisper", "guard", "safeguard", "orpheus", "tts")


def is_chat_model(model_id: str) -> bool:
    m = model_id.lower()
    return not any(x in m for x in _NON_CHAT)


class GroqClient(OpenAICompatClient):
    provider = "groq"

    def __init__(self, api_key: str, model: str, **kw):
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set")
        super().__init__(GROQ_BASE_URL, api_key, model, **kw)

    def list_models(self) -> list[str]:
        return [m for m in super().list_models() if is_chat_model(m)]
