"""ChainRsum write path (architecture W1-W8), run after each finished session.

W1 receive session -> W2 preprocess -> W3/W4 extract facts + assign categories (P_cat)
-> W5 merge/create category (cosine vs γ) -> W6 per-category recursive update (P_m)
-> W7 create versioned node (text, delta, embedding) -> W8 append to chain.
Categories without new facts get no new node. Nothing is ever overwritten.
"""
from __future__ import annotations

from ..dialogue import Session, Turn
from ..llm.base import LLMError
from ..memory.models import Category, Node
from ..memory.store import MemoryStore
from ..trace import Trace
from .categorizer import Fact, assign_categories, extract_facts
from .config import ChainRsumConfig
from .updater import EMPTY, _norm, compute_delta, enforce_k_cap, sentences, update_category


def preprocess(session: Session) -> Session:
    """W2: drop empty turns and normalise whitespace."""
    turns = [Turn(t.speaker, " ".join(t.text.split())) for t in session.turns if t.text.strip()]
    return Session(turns, session.session_id, session.meta)


def shared_categories(facts: list[Fact]) -> dict[str, set[str]]:
    """Categories that received the same normalised fact text in this session (spec §8.4:
    a fact fitting several categories marks the nodes shared_with each other)."""
    by_fact: dict[str, set[str]] = {}
    for f in facts:
        by_fact.setdefault(_norm(f.fact), set()).add(f.category)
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
    store.check_embed_model(getattr(embedder, "model", ""))
    session = preprocess(session)
    trace.emit("session_received", session_id=session.session_id, turns=len(session.turns))

    res = extract_facts(llm, session, store.categories())
    trace.emit("facts_extracted", session_id=session.session_id, parse_ok=res.ok,
               attempts=res.attempts,
               facts=[{"category": f.proposed, "speaker": f.speaker, "fact": f.fact} for f in res.value])
    pending_cats: list[Category] = []
    facts: list[Fact] = assign_categories(res.value, store, embedder, cfg.gamma,
                                          session.session_id, trace,
                                          commit=False, created_out=pending_cats)
    if not facts:
        trace.emit("write_done", session_id=session.session_id, nodes=[])
        return []

    by_cat: dict[str, list[Fact]] = {}
    seen_by_cat: dict[str, set[str]] = {}
    for f in facts:
        by_cat.setdefault(f.category, [])
        seen = seen_by_cat.setdefault(f.category, set())
        key = _norm(f.fact)
        if key not in seen:
            seen.add(key)
            by_cat[f.category].append(f)
    links = shared_categories(facts)

    # W6: one recursive update per touched category (+ one retry if above K sentences).
    drafts: list[tuple[str, str, str, bool]] = []  # (category, new_text, delta, k_retried)
    for cat, cat_facts in by_cat.items():
        prev = store.last_node(cat)
        prev_text = prev.text if prev else EMPTY
        try:
            new_text = update_category(llm, cat, prev_text, cat_facts, cfg.K,
                                       grounded=cfg.grounded_pm)
            if new_text:
                new_text, k_retried = enforce_k_cap(llm, cat, new_text, cfg.K)
            else:
                k_retried = False
        except LLMError as e:
            trace.emit("node_skipped", category=cat, reason=str(e))
            continue
        if not new_text:
            trace.emit("node_skipped", category=cat, reason="empty update")
            continue
        drafts.append((cat, new_text, compute_delta(prev_text, new_text), k_retried))

    # W7/W8: embed all new versions in one call first; persist new categories only
    # when their node actually succeeds so failures never leave orphan empty chains.
    vecs = embedder.embed([d[1] for d in drafts]) if drafts else []
    new_cats_by_name = {c.name: c for c in pending_cats}
    nodes = []
    for (cat, text, delta, k_retried), vec in zip(drafts, vecs):
        if cat in new_cats_by_name:
            store.add_category(new_cats_by_name.pop(cat))
        node = store.append(Node(category=cat, version=0, session_id=session.session_id,
                                 text=text, delta=delta, embedding=vec,
                                 source_refs=[session.session_id],
                                 shared_with=sorted(links.get(cat, set()))))
        nodes.append(node)
        sent_n = len(sentences(text))
        trace.emit("node_created", node_id=node.node_id, category=cat, version=node.version,
                   session_id=session.session_id, text=text, delta=delta,
                   shared_with=node.shared_with, sentence_count=sent_n,
                   k_retried=k_retried, over_k_cap=sent_n > cfg.K)
    trace.emit("write_done", session_id=session.session_id, nodes=[n.node_id for n in nodes])
    return nodes
