"""Non-memory baselines from the Rsum paper.

ContextOnlyEngine (paper §5.3, prompt Table B.12): no memory; the LLM gets all
past sessions concatenated with the current dialogue context.
BM25/DPR retrieval baselines are added with the eval harness (Phase 5).
"""
from __future__ import annotations

from ..dialogue import Session, Turn, render_turns
from ..prompts import render
from ..trace import Trace
from .base import MemoryEngine, Retrieval, clean_response


class ContextOnlyEngine(MemoryEngine):
    name = "context_only"

    def __init__(self, llm, temperature: float = 0.0, style: str = "paper"):
        super().__init__(llm, style=style)
        self.temperature = temperature
        self.past: list[Session] = []

    def write(self, session: Session, trace: Trace | None = None) -> None:
        self.past.append(session)  # no LLM call: history is kept verbatim

    def read(self, query: str, context: list[Turn], trace: Trace) -> Retrieval:
        text = "\n\n".join(render_turns(s.turns) for s in self.past)
        ret = Retrieval(memory_text=text, items=[{"id": f"session:{s.session_id}"} for s in self.past])
        trace.emit("context_injected", engine=self.name, sessions=len(self.past), tokens=ret.tokens)
        return ret

    def generate(self, context: list[Turn], retrieval: Retrieval, trace: Trace) -> str:
        dialog = "\n\n".join(x for x in (retrieval.memory_text, render_turns(context)) if x)
        prompt = render("context_only", dialog=dialog)
        r = self.llm.chat(self._response_messages(prompt),
                          temperature=self.temperature, purpose="context_only")
        return clean_response(r.text)

    def get_state(self) -> dict:
        return {"past": [{"session_id": s.session_id,
                          "turns": [[t.speaker, t.text] for t in s.turns]} for s in self.past]}

    def load_state(self, state: dict) -> None:
        self.past = [Session([Turn(sp, tx) for sp, tx in s["turns"]], s["session_id"])
                     for s in state.get("past", [])]
