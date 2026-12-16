"""Embedding helpers for the memory store (one fixed embedding model everywhere)."""
from __future__ import annotations

import numpy as np

from ..llm.base import cosine

__all__ = ["category_text", "cosine", "best_match"]


def category_text(name: str, description: str = "") -> str:
    """Text embedded for a category. Single words embed poorly (spec §4.5), so the
    name is combined with a description or example facts."""
    return f"{name}: {description}".strip().rstrip(":") if description else name


def best_match(vec: np.ndarray, candidates: dict[str, np.ndarray]) -> tuple[str | None, float]:
    """(name, cosine) of the most similar candidate vector; (None, -1.0) if none."""
    best, score = None, -1.0
    for name, v in candidates.items():
        s = cosine(vec, v)
        if s > score:
            best, score = name, s
    return best, score
