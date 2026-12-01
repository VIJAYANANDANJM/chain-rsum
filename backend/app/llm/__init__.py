"""Provider abstraction: chat + embeddings behind one interface, with caching,
metering, rate limiting, JSON retry/fallback and judge logging."""
from .base import ChatResult, EmbedClient, LLMClient, LLMError, cosine
from .factory import make_embedder, make_llm
from .json_utils import JsonResult, chat_json, parse_json
from .judge_log import judge_json
from .meter import metered

__all__ = [
    "ChatResult", "EmbedClient", "LLMClient", "LLMError", "cosine",
    "make_llm", "make_embedder", "JsonResult", "chat_json", "parse_json",
    "judge_json", "metered",
]
