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
from typing import Iterator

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

    # ---- generation (shared; engines only build their response prompt) ----
    temperature: float = 0.0
    response_purpose: str = "response"

    @abstractmethod
    def response_prompt(self, context: list[Turn], retrieval: Retrieval) -> str:
        """The engine's response prompt (e.g. Rsum Table 2, ChainRsum P_r)."""

    def generate(self, context: list[Turn], retrieval: Retrieval, trace: Trace) -> str:
        r = self.llm.chat(self._response_messages(self.response_prompt(context, retrieval)),
                          temperature=self.temperature, purpose=self.response_purpose)
        return clean_response(r.text)

    def generate_stream(self, context: list[Turn], retrieval: Retrieval,
                        trace: Trace) -> Iterator[str]:
        """Yield the reply as text chunks. The first ~32 characters are buffered so a
        leading role label ("Assistant:") can be stripped before anything is shown."""
        msgs = self._response_messages(self.response_prompt(context, retrieval))
        buf, released = "", False
        for item in self.llm.chat_stream(msgs, temperature=self.temperature,
                                         purpose=self.response_purpose):
            if not isinstance(item, str):
                continue
            if released:
                yield item
                continue
            buf += item
            if len(buf) >= 32:
                released = True
                yield _PREFIX_RE.sub("", buf.lstrip(), count=1)
        if not released and buf:
            yield clean_response(buf)

    def respond(self, context: list[Turn], trace: Trace | None = None) -> Reply:
        """Reply to the last user turn in `context` (the current session so far)."""
        trace = trace or Trace()
        query = next((t.text for t in reversed(context) if t.speaker == USER), "")
        with metered() as m:
            retrieval = self.read(query, context, trace)
            text = self.generate(context, retrieval, trace)
        trace.emit("response", text=text, tokens=approx_tokens(text))
        return Reply(text=text, retrieval=retrieval, usage=m.summary(), trace=trace.events)

    def respond_stream(self, context: list[Turn],
                       trace: Trace | None = None) -> Iterator[str | Reply]:
        """Like respond(), but yields reply text chunks as they arrive and finally the
        Reply (with the cleaned full text). Trace events go to `trace`'s sink live."""
        trace = trace or Trace()
        query = next((t.text for t in reversed(context) if t.speaker == USER), "")
        parts: list[str] = []
        with metered() as m:
            retrieval = self.read(query, context, trace)
            for chunk in self.generate_stream(context, retrieval, trace):
                parts.append(chunk)
                yield chunk
        text = clean_response("".join(parts))
        trace.emit("response", text=text, tokens=approx_tokens(text))
        yield Reply(text=text, retrieval=retrieval, usage=m.summary(), trace=trace.events)

    # ---- persistence -----------------------------------------------------
    @abstractmethod
    def get_state(self) -> dict: ...

    @abstractmethod
    def load_state(self, state: dict) -> None: ...
