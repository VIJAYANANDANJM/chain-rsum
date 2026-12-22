"""Provider-neutral interfaces for chat models and embedding models.

Every engine talks only to `LLMClient.chat()` and `EmbedClient.embed()`, so the
provider (Groq, Gemini, Ollama, any OpenAI-compatible server) is a config choice.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

Message = dict  # {"role": "system"|"user"|"assistant", "content": str}


class LLMError(RuntimeError):
    """A provider call failed after retries (HTTP error, timeout, empty reply)."""

    def __init__(self, message: str, status: int | None = None, daily: bool = False):
        super().__init__(message)
        self.status = status
        self.daily = daily  # True when a per-day quota (not a per-minute limit) is exhausted


@dataclass
class ChatResult:
    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False
    raw: dict = field(default_factory=dict, repr=False)


@runtime_checkable
class LLMClient(Protocol):
    provider: str
    model: str

    def chat(
        self,
        messages: list[Message],
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> ChatResult: ...

    def list_models(self) -> list[str]: ...


@runtime_checkable
class EmbedClient(Protocol):
    provider: str
    model: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim)."""
        ...


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two 1-D vectors (0.0 if either is all zeros)."""
    if a.shape != b.shape:
        raise ValueError(
            f"Embedding dimension mismatch ({a.shape} vs {b.shape}). "
            "Stored vectors and the configured embedding model must match."
        )
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
