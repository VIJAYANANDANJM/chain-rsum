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


def trim_context(turns: list[Turn], max_tokens: int) -> list[Turn]:
    """Keep the most recent turns that fit in `max_tokens` (approx.), always keeping
    the last turn. Long real chats would otherwise exceed per-request limits."""
    out: list[Turn] = []
    used = 0
    for t in reversed(turns):
        cost = approx_tokens(t.text) + 2
        if out and used + cost > max_tokens:
            break
        out.append(t)
        used += cost
    out.reverse()
    while len(out) > 1 and out[0].speaker != USER:  # start the window on a user turn
        out.pop(0)
    return out


def chunk_session(session: Session, max_tokens: int) -> list[Session]:
    """Split a long session into consecutive chunks of about `max_tokens` each, so one
    write-path request stays under provider limits. Short sessions are returned as is.
    Chunks keep the session id (they are written in order, as one session)."""
    chunks: list[list[Turn]] = [[]]
    used = 0
    for t in session.turns:
        cost = approx_tokens(t.text) + 2
        if chunks[-1] and used + cost > max_tokens:
            chunks.append([])
            used = 0
        chunks[-1].append(t)
        used += cost
    if len(chunks) == 1:
        return [session]
    return [Session(c, session.session_id, {**session.meta, "chunk": i + 1, "chunks": len(chunks)})
            for i, c in enumerate(chunks)]
