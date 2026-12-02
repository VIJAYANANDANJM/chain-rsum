"""ChainRsum write path (architecture W1-W8), run after each finished session.

W1 receive session -> W2 preprocess -> W3/W4 extract facts + assign categories (P_cat)
-> W5 merge/create category (cosine vs γ) -> W6 per-category recursive update (P_m)
-> W7 create versioned node (text, delta, embedding) -> W8 append to chain.
Categories without new facts get no new node. Nothing is ever overwritten.
"""
from __future__ import annotations

from ..dialogue import Session, Turn
from ..llm.base import LLMError
from ..memory.models import Node
from ..memory.store import MemoryStore
from ..trace import Trace
from .categorizer import Fact, assign_categories, extract_facts
from .config import ChainRsumConfig
from .hierarchy import maybe_merge, maybe_split
from .updater import EMPTY, compute_delta, update_category


def preprocess(session: Session) -> Session:
    """W2: drop empty turns and normalise whitespace."""
    turns = [Turn(t.speaker, " ".join(t.text.split())) for t in session.turns if t.text.strip()]
    return Session(turns, session.session_id, session.meta)


def shared_categories(facts: list[Fact]) -> dict[str, set[str]]:
    """Categories that received the same fact text in this session (spec §8.4:
    a fact fitting several categories marks the nodes shared_with each other)."""
    by_fact: dict[str, set[str]] = {}
    for f in facts:
        by_fact.setdefault(" ".join(f.fact.lower().split()), set()).add(f.category)
    links: dict[str, set[str]] = {}
    for cats in by_fact.values():
        if len(cats) > 1:
            for c in cats:
                links.setdefault(c, set()).update(cats - {c})
    return links


def write_session(session: Session, store: MemoryStore, llm, embedder,
                  cfg: ChainRsumConfig | None = None, trace: Trace | None = None) -> list[Node]:
    """Run W1-W8 for one finished session. Writes for the same profile are serialised."""
    with store.profile_lock():
        return _write_session(session, store, llm, embedder, cfg, trace)


def _write_session(session: Session, store: MemoryStore, llm, embedder,
                   cfg: ChainRsumConfig | None, trace: Trace | None) -> list[Node]:
    cfg = cfg or ChainRsumConfig()
    trace = trace or Trace()
    session = preprocess(session)
    trace.emit("session_received", session_id=session.session_id, turns=len(session.turns))

    res = extract_facts(llm, session, store.categories(active_only=True))
    trace.emit("facts_extracted", session_id=session.session_id, parse_ok=res.ok,
               attempts=res.attempts,
               facts=[{"category": f.proposed, "speaker": f.speaker, "fact": f.fact} for f in res.value])
    facts: list[Fact] = assign_categories(res.value, store, embedder, cfg.gamma,
                                          session.session_id, trace)
    if not facts:
        trace.emit("write_done", session_id=session.session_id, nodes=[])
        return []

    by_cat: dict[str, list[Fact]] = {}
    for f in facts:
        by_cat.setdefault(f.category, [])
        if f.fact not in {x.fact for x in by_cat[f.category]}:
            by_cat[f.category].append(f)
    links = shared_categories(facts)

    # W6: one recursive update per touched category.
    drafts: list[tuple[str, str, str]] = []  # (category, new_text, delta)
    for cat, cat_facts in by_cat.items():
        prev = store.last_node(cat)
        prev_text = prev.text if prev else EMPTY
        try:
            new_text = update_category(llm, cat, prev_text, cat_facts, cfg.K)
        except LLMError as e:
            trace.emit("node_skipped", category=cat, reason=str(e))
            continue
        if not new_text:
            trace.emit("node_skipped", category=cat, reason="empty update")
            continue
        drafts.append((cat, new_text, compute_delta(prev_text, new_text)))

    # W7/W8: embed all new versions in one call, then append (never overwrite).
    vecs = embedder.embed([d[1] for d in drafts]) if drafts else []
    nodes = []
    for (cat, text, delta), vec in zip(drafts, vecs):
        node = store.append(Node(category=cat, version=0, session_id=session.session_id,
                                 text=text, delta=delta, embedding=vec,
                                 source_refs=[session.session_id],
                                 shared_with=sorted(links.get(cat, set()))))
        nodes.append(node)
        trace.emit("node_created", node_id=node.node_id, category=cat, version=node.version,
                   session_id=session.session_id, text=text, delta=delta,
                   shared_with=node.shared_with)
    # D4: grow the category tree where a chain got full; then tidy tiny similar siblings.
    if cfg.hierarchy:
        for n in list(nodes):
            nodes += maybe_split(store, n.category, llm, embedder, cfg, session.session_id, trace)
        parents = {c.parent for n in nodes if (c := store.category(n.category)) and c.parent}
        for p in sorted(parents):
            merged = maybe_merge(store, p, llm, embedder, cfg, session.session_id, trace)
            if merged:
                nodes.append(merged)
    trace.emit("write_done", session_id=session.session_id, nodes=[n.node_id for n in nodes])
    return nodes
