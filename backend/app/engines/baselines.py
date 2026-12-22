"""Non-memory and lexical retrieval baselines from the Rsum paper.

ContextOnlyEngine (paper §5.3, prompt Table B.12): no memory; the LLM gets all
past sessions concatenated with the current dialogue context.
BM25Engine (paper §5.3, prompt Table B.13): top-k past utterances by BM25.
"""
from __future__ import annotations

import math
import re

import numpy as np

from ..dialogue import Session, Turn, render_turns
from ..llm.base import cosine
from ..prompts import render
from ..trace import Trace
from .base import MemoryEngine, Retrieval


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

    response_purpose = "context_only"

    def response_prompt(self, context: list[Turn], retrieval: Retrieval) -> str:
        dialog = "\n\n".join(x for x in (retrieval.memory_text, render_turns(context)) if x)
        return render("context_only", dialog=dialog)

    def get_state(self) -> dict:
        return {"past": [{"session_id": s.session_id,
                          "turns": [[t.speaker, t.text] for t in s.turns]} for s in self.past]}

    def load_state(self, state: dict) -> None:
        self.past = [Session([Turn(sp, tx) for sp, tx in s["turns"]], s["session_id"])
                     for s in state.get("past", [])]


_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an the i you me my your is are was were be been am do does did to of in on at for "
            "with and or but it its this that so we they he she what when where how who".split())


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Engine(MemoryEngine):
    """Retrieval baseline from the Rsum paper (§5.3, prompt Table B.13): keep every past
    utterance; for each query retrieve the top-k by BM25 (k = 3 or 5 in the paper)."""
    name = "bm25"
    response_purpose = "bm25"

    def __init__(self, llm, temperature: float = 0.0, style: str = "paper", k: int = 3,
                 k1: float = 1.5, b: float = 0.75):
        super().__init__(llm, style=style)
        self.temperature = temperature
        self.k, self.k1, self.b = k, k1, b
        self.docs: list[dict] = []  # {"session_id", "text"} with the speaker label

    def write(self, session: Session, trace: Trace | None = None) -> None:
        for t in session.turns:
            self.docs.append({"session_id": session.session_id, "text": render_turns([t])})

    def _scores(self, query: str) -> list[float]:
        q = _tokens(query)
        toks = [_tokens(d["text"]) for d in self.docs]
        n = len(toks)
        if not n or not q:
            return [0.0] * n
        avgdl = sum(len(t) for t in toks) / n or 1.0
        df = {w: sum(1 for t in toks if w in t) for w in set(q)}
        out = []
        for t in toks:
            tf = {w: t.count(w) for w in set(q)}
            s = 0.0
            for w in q:
                if not tf[w]:
                    continue
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * len(t) / avgdl))
            out.append(s)
        return out

    def read(self, query: str, context: list[Turn], trace: Trace) -> Retrieval:
        scores = self._scores(query)
        top = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i])[: self.k]
        top.sort()  # keep conversation order
        picked = [self.docs[i] for i in top]
        ret = Retrieval(memory_text="\n".join(d["text"] for d in picked),
                        items=[{"id": f"utt:{i}", "session_id": self.docs[i]["session_id"],
                                "text": self.docs[i]["text"], "score": round(scores[i], 3)} for i in top])
        trace.emit("utterances_retrieved", engine=self.name, k=self.k, tokens=ret.tokens,
                   items=[{"session_id": d["session_id"], "text": d["text"][:120]} for d in picked])
        return ret

    def response_prompt(self, context: list[Turn], retrieval: Retrieval) -> str:
        return render("bm25_response", retrieved=retrieval.memory_text or "none",
                      dialog=render_turns(context))

    def get_state(self) -> dict:
        return {"docs": list(self.docs), "k": self.k}

    def load_state(self, state: dict) -> None:
        self.docs = list(state.get("docs", []))


# ------------------------------------------------------------------ Flat RAG
class FlatRAGEngine(MemoryEngine):
    """Flat dense-RAG baseline: embed every past utterance without categories, version
    chains, summaries, or reflective search; retrieve top-k utterances by cosine."""
    name = "flat_rag"
    response_purpose = "flat_rag"

    def __init__(self, llm, *, embedder=None, temperature: float = 0.0,
                 style: str = "paper", k: int = 5):
        super().__init__(llm, style=style)
        if embedder is None:
            from ..llm.factory import make_embedder
            embedder = make_embedder()
        self.embedder = embedder
        self.temperature = temperature
        self.k = k
        self.docs: list[dict] = []       # {"session_id", "text"}
        self.vectors: list[np.ndarray] = []

    def write(self, session: Session, trace: Trace | None = None) -> None:
        batch = [{"session_id": session.session_id, "text": render_turns([t])}
                 for t in session.turns if t.text.strip()]
        if not batch:
            return
        vecs = self.embedder.embed([d["text"] for d in batch])
        self.docs.extend(batch)
        self.vectors.extend(np.asarray(v, dtype=np.float32) for v in vecs)
        if trace is not None:
            trace.emit("flat_indexed", engine=self.name, session_id=session.session_id,
                       chunks=len(batch))

    def read(self, query: str, context: list[Turn], trace: Trace) -> Retrieval:
        if not self.docs or not query.strip():
            ret = Retrieval(memory_text="", items=[])
            trace.emit("utterances_retrieved", engine=self.name, k=self.k, tokens=0, items=[])
            return ret
        q = self.embedder.embed([query])[0]
        scores = [cosine(q, v) for v in self.vectors]
        top = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))[: self.k]
        top.sort()  # preserve conversation order when injecting into prompt
        picked = [self.docs[i] for i in top]
        ret = Retrieval(
            memory_text="\n".join(d["text"] for d in picked),
            items=[
                {"id": f"utt:{i}", "session_id": self.docs[i]["session_id"],
                 "text": self.docs[i]["text"], "score": round(scores[i], 4)}
                for i in top
            ],
        )
        trace.emit("utterances_retrieved", engine=self.name, k=self.k, tokens=ret.tokens,
                   items=[{"session_id": d["session_id"], "text": d["text"][:120],
                           "score": round(scores[i], 4)} for i, d in zip(top, picked)])
        return ret

    def response_prompt(self, context: list[Turn], retrieval: Retrieval) -> str:
        return render("bm25_response", retrieved=retrieval.memory_text or "none",
                      dialog=render_turns(context))

    def get_state(self) -> dict:
        return {"docs": list(self.docs), "vectors": [v.tolist() for v in self.vectors], "k": self.k}

    def load_state(self, state: dict) -> None:
        self.docs = list(state.get("docs", []))
        self.vectors = [np.asarray(v, dtype=np.float32) for v in state.get("vectors", [])]
