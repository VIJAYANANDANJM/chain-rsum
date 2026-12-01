"""Rsum baseline, faithful to Wang et al. (2025), Algorithm 1:

    M_0 = "none"
    M_i = LLM(S_i, M_{i-1}, P_m)     after each session   (Table 1 prompt)
    r_t = LLM(C_t, M_N, P_r)         for each reply       (Table 2 prompt)

One global memory, rewritten (overwritten) after every session and injected in
full into every reply. Temperature 0 for both steps, as in the paper.
Old memories are kept in `history` for inspection only; reading uses M_N alone.
"""
from __future__ import annotations

from ..dialogue import Session, Turn, render_turns
from ..prompts import render
from ..trace import Trace
from .base import MemoryEngine, Retrieval, clean_response

EMPTY_MEMORY = "none"


class RsumEngine(MemoryEngine):
    name = "rsum"

    def __init__(self, llm, temperature: float = 0.0, style: str = "paper"):
        super().__init__(llm, style=style)
        self.temperature = temperature
        self.memory = EMPTY_MEMORY
        self.history: list[dict] = []  # [{session_id, memory}] for the inspector only

    def write(self, session: Session, trace: Trace | None = None) -> None:
        prompt = render("rsum_memory", memory=self.memory, session=render_turns(session.turns))
        r = self.llm.chat([{"role": "user", "content": prompt}],
                          temperature=self.temperature, purpose="rsum_memory")
        before, after = self.memory, r.text.strip() or self.memory
        self.memory = after
        self.history.append({"session_id": session.session_id, "memory": after})
        if trace:
            trace.emit("memory_updated", engine=self.name, session_id=session.session_id,
                       before=before, after=after)

    def read(self, query: str, context: list[Turn], trace: Trace) -> Retrieval:
        ret = Retrieval(memory_text=self.memory,
                        items=[{"id": "rsum", "text": self.memory}])
        trace.emit("memory_injected", engine=self.name, tokens=ret.tokens)
        return ret

    def generate(self, context: list[Turn], retrieval: Retrieval, trace: Trace) -> str:
        prompt = render("rsum_response", memory=retrieval.memory_text,
                        context=render_turns(context))
        r = self.llm.chat(self._response_messages(prompt),
                          temperature=self.temperature, purpose="rsum_response")
        return clean_response(r.text)

    def get_state(self) -> dict:
        return {"memory": self.memory, "history": list(self.history)}

    def load_state(self, state: dict) -> None:
        self.memory = state.get("memory", EMPTY_MEMORY)
        self.history = list(state.get("history", []))
