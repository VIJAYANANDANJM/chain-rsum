"""Common interface for memory engines (Rsum, ChainRsum, baselines).

Lifecycle per user/profile:
    engine.write(session)       after a session ends (write path)
    engine.respond(context)     for each user message (read path + generation)
State is a plain dict (`get_state` / `load_state`) so the store can persist it.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..dialogue import USER, Session, Turn, approx_tokens
from ..llm.meter import metered
from ..prompts import render
from ..trace import Trace


@dataclass
class Retrieval:
    """Memory selected for one query, exactly as injected into the response prompt."""
    memory_text: str
    items: list[dict] = field(default_factory=list)  # e.g. nodes with ids/versions

    @property
    def tokens(self) -> int:
        return approx_tokens(self.memory_text)


@dataclass
class Reply:
    text: str
    retrieval: Retrieval
    usage: dict            # meter summary for this reply (calls, tokens, latency)
    trace: list[dict]


_PREFIX_RE = re.compile(
    r"^\s*(?:\[(?:assistant|response|bot|output)\]\s*:?|(?:assistant|response|bot|output)\s*:)\s*",
    re.IGNORECASE)


def clean_response(text: str) -> str:
    """Strip role labels / wrapping quotes some models add (e.g. 'Assistant: ...')."""
    t = _PREFIX_RE.sub("", text.strip()).strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    return t


RESPONSE_STYLES = {"paper": None, "chat": "style_chat"}


class MemoryEngine(ABC):
    name: str = "base"

    def __init__(self, llm, style: str = "paper"):
        """`style`: "paper" = paper prompts only (default, faithful); "chat" = add the same
        short-reply system message (prompts/style_chat.txt) for every engine."""
        if style not in RESPONSE_STYLES:
            raise ValueError(f"unknown style {style!r}; expected one of {sorted(RESPONSE_STYLES)}")
        self.llm = llm
        self.style = style

    def _response_messages(self, prompt: str) -> list[dict]:
        """Messages for the final response call (same wrapper for every engine)."""
        tmpl = RESPONSE_STYLES[self.style]
        msgs = [{"role": "system", "content": render(tmpl)}] if tmpl else []
        return msgs + [{"role": "user", "content": prompt}]

    # ---- write path ------------------------------------------------------
    @abstractmethod
    def write(self, session: Session, trace: Trace | None = None) -> None: ...

    # ---- read path -------------------------------------------------------
    @abstractmethod
    def read(self, query: str, context: list[Turn], trace: Trace) -> Retrieval: ...

    @abstractmethod
    def generate(self, context: list[Turn], retrieval: Retrieval, trace: Trace) -> str: ...

    def respond(self, context: list[Turn], trace: Trace | None = None) -> Reply:
        """Reply to the last user turn in `context` (the current session so far)."""
        trace = trace or Trace()
        query = next((t.text for t in reversed(context) if t.speaker == USER), "")
        with metered() as m:
            retrieval = self.read(query, context, trace)
            text = self.generate(context, retrieval, trace)
        trace.emit("response", text=text, tokens=approx_tokens(text))
        return Reply(text=text, retrieval=retrieval, usage=m.summary(), trace=trace.events)

    # ---- persistence -----------------------------------------------------
    @abstractmethod
    def get_state(self) -> dict: ...

    @abstractmethod
    def load_state(self, state: dict) -> None: ...
