"""ChainRsum engine: category chains of versioned recursive summaries (write) +
similarity-anchored, bidirectional, self-reflective search (read).

    engine = ChainRsumEngine(llm)                    # full system (V9)
    engine = ChainRsumEngine(llm, variant="V4")      # ablation
By default each engine instance gets its own throwaway in-memory store (one
benchmark dialogue = one profile); the app passes a persistent MemoryStore.
"""
from __future__ import annotations

import uuid

from ..db import Database, get_db
from ..dialogue import Session, Turn
from ..memory.store import MemoryStore
from ..pipeline.config import ChainRsumConfig, variant as get_variant
from ..pipeline.context import build_prompt, dedupe, render_memory
from ..pipeline.searcher import search
from ..pipeline.writer import write_session
from ..trace import Trace
from .base import MemoryEngine, Retrieval


class ChainRsumEngine(MemoryEngine):
    name = "chainrsum"

    def __init__(self, llm, *, embedder=None, store: MemoryStore | None = None,
                 cfg: ChainRsumConfig | None = None, variant: str | None = None,
                 style: str = "paper", log_db: Database | None = None,
                 run_id: str | None = None, local_judge=None):
        super().__init__(llm, style=style)
        if embedder is None:
            from ..llm.factory import make_embedder
            embedder = make_embedder()
        self.embedder = embedder
        self.cfg = cfg or get_variant(variant)
        self.variant = (variant or "V9").upper()
        self.store = store or MemoryStore(Database(":memory:"), profile=f"tmp-{uuid.uuid4().hex[:8]}",
                                          embed_model=getattr(embedder, "model", ""))
        self.log_db = log_db if log_db is not None else get_db()  # judge_log destination
        self.run_id = run_id
        self.local_judge = local_judge

    # ---- write path (W1-W8) ---------------------------------------------
    def write(self, session: Session, trace: Trace | None = None) -> None:
        write_session(session, self.store, self.llm, self.embedder, self.cfg, trace)

    # ---- read path (R1-R10) ---------------------------------------------
    def read(self, query: str, context: list[Turn], trace: Trace) -> Retrieval:
        res = search(query, self.store, self.llm, self.embedder, self.cfg, trace,
                     db=self.log_db, run_id=self.run_id, local_judge=self.local_judge,
                     context=context)
        if self.cfg.dedupe:
            items, removed = dedupe(
                res.nodes,
                embedder=self.embedder if self.cfg.semantic_dedupe_sim > 0 else None,
                sim_threshold=self.cfg.semantic_dedupe_sim,
            )
            trace.emit("dedupe", removed_sentences=removed, semantic_dedupe_sim=self.cfg.semantic_dedupe_sim,
                       dropped=[n.node_id for n in res.nodes if n.node_id not in {x.node_id for x, _ in items}])
        else:
            items = [(n, n.text) for n in res.nodes]
        memory_text = render_memory(items) if items else ""
        ret = Retrieval(memory_text=memory_text, items=[
            {"node_id": n.node_id, "category": n.category, "version": n.version,
             "session_id": n.session_id, "role": res.roles.get(n.node_id, ""), "text": t}
            for n, t in items])
        trace.emit("memory_injected", engine=self.name, variant=self.variant, tokens=ret.tokens,
                   nodes=[i["node_id"] for i in ret.items], stop_reason=res.stop_reason)
        return ret

    response_purpose = "P_r"

    def response_prompt(self, context: list[Turn], retrieval: Retrieval) -> str:
        return build_prompt(retrieval.memory_text or "none", context)

    # ---- persistence ------------------------------------------------------
    def get_state(self) -> dict:
        """Snapshot for eval logs (the persistent copy lives in the store's tables)."""
        return self.store.export() | {"variant": self.variant, "config": self.cfg.to_dict()}

    def load_state(self, state: dict) -> None:
        raise NotImplementedError("ChainRsum state lives in MemoryStore; pass store=...")
