"""Structured trace events emitted by every engine step.

The same events feed the UI (Memory Inspector, SSE stream) and the eval logs.
Each event is a flat dict: {"type": ..., "t": <unix time>, ...payload}.

Event types so far:
  Rsum:      memory_updated{session_id, before, after}, memory_injected{tokens}
  Baselines: context_injected{sessions, tokens}
  All:       response{text, tokens}
(ChainRsum adds categories_selected, anchor, sufficiency, expand, stop_reason ...)
"""
from __future__ import annotations

import time
from typing import Callable


class Trace:
    def __init__(self, sink: Callable[[dict], None] | None = None):
        self.events: list[dict] = []
        self._sink = sink

    def emit(self, type_: str, **data) -> dict:
        ev = {"type": type_, "t": round(time.time(), 3), **data}
        self.events.append(ev)
        if self._sink:
            self._sink(ev)
        return ev

    def of_type(self, type_: str) -> list[dict]:
        return [e for e in self.events if e["type"] == type_]
