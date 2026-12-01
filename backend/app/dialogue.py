"""Dialogue data shared by engines, datasets, the app and the eval harness.

Speakers are normalised to "user" and "assistant" (the bot whose replies we
generate). Rendering uses "User:" / "Assistant:" labels, as in Rsum's prompts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

USER, ASSISTANT = "user", "assistant"
_LABEL = {USER: "User", ASSISTANT: "Assistant"}


@dataclass
class Turn:
    speaker: str  # "user" | "assistant"
    text: str

    def __post_init__(self):
        if self.speaker not in _LABEL:
            raise ValueError(f"speaker must be 'user' or 'assistant', got {self.speaker!r}")


@dataclass
class Session:
    turns: list[Turn]
    session_id: int | str = 0
    meta: dict = field(default_factory=dict)  # e.g. time gap, gold summary


def render_turns(turns: list[Turn]) -> str:
    return "\n".join(f"{_LABEL[t.speaker]}: {t.text.strip()}" for t in turns)


def approx_tokens(text: str) -> int:
    """Provider-independent token estimate (~4 chars/token), used to compare how
    much memory each engine injects. Same function for every engine."""
    return (len(text) + 3) // 4 if text else 0
