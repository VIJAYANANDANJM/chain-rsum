"""ChainRsum read path, steps R2-R8 (spec §4.4):

R3 select categories (P_sel; [] -> no memory)
R2/R4 embed query; starting context per selected chain = top-k most similar versions
      ∪ the newest version (no LLM; design update D2 — the spec used top-1 only)
R7 loop: sufficient? (P_suf) -> stop | R5 expand older/newer neighbours (P_nbr)
     | R6 if chains are exhausted, jump via shared_with links | stop at T_max
R8 de-duplicate (done by the engine via context.dedupe), keep chain order.

Termination: every candidate is visited at most once and chains are finite, so the
loop ends with one of: sufficient, exhausted, t_max, fixed_k, anchor_only.
Ablation modes (config.mode/expand/sufficiency/shared_fallback) select V1-V11.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..dialogue import USER, Turn, render_turns
from ..llm.base import cosine
from ..memory.models import Node
from ..memory.store import MemoryStore
from ..trace import Trace
from .config import ChainRsumConfig
from .context import order_nodes
from .judge import is_sufficient, neighbour_helps, resolve_local_judge, select_categories


@dataclass
class SearchResult:
    nodes: list[Node]                       # chain order
    stop_reason: str
    categories: list[str] = field(default_factory=list)
    roles: dict[str, str] = field(default_factory=dict)  # node_id -> anchor|neighbour|shared|newest|all


def _frontier(store: MemoryStore, nodes: list[Node], direction: str) -> list[Node]:
    out = []
    for n in nodes:
        for nb in store.neighbors(n):
            if direction == "older" and nb.version > n.version:
                continue
            out.append(nb)
    return out


def _recent_dialogue(context: list[Turn] | None, query: str, max_turns: int = 3) -> str:
    """Return the last `max_turns` turns preceding the current user query."""
    if not context:
        return ""
    prior = context[:-1] if (context[-1].speaker == USER and context[-1].text == query) else list(context)
    return render_turns(prior[-max_turns:]) if prior else ""


def search(query: str, store: MemoryStore, llm, embedder, cfg: ChainRsumConfig,
           trace: Trace, db=None, run_id: str | None = None, local_judge=None,
           context: list[Turn] | None = None) -> SearchResult:
    chains = store.chains()
    # Only active (leaf) categories are selectable; split parents remain reachable as
    # history through the tree-aware neighbours used by expansion (D4).
    cats = [c for c in store.categories(active_only=True) if chains.get(c.name)]
    active = {c.name for c in cats}

    # ---- non-reflective ablation modes ------------------------------------
    if cfg.mode in ("latest_all", "all_nodes"):
        role = "newest" if cfg.mode == "latest_all" else "all"
        if cfg.mode == "latest_all":  # newest version of every active (leaf) chain
            nodes = [ch[-1] for name, ch in chains.items() if ch and name in active]
        else:                         # every version of every chain, split history included
            nodes = [n for ch in chains.values() for n in ch]
        trace.emit("categories_selected", categories=list(chains), available=list(chains),
                   mode=cfg.mode, parse_ok=True)
        trace.emit("stop_reason", reason=cfg.mode)
        nodes = order_nodes(nodes)
        return SearchResult(nodes, cfg.mode, list(chains), {n.node_id: role for n in nodes})

    # ---- R3: category selection -------------------------------------------
    if not cats:
        trace.emit("categories_selected", categories=[], available=[], parse_ok=True,
                   note="memory is empty")
        trace.emit("stop_reason", reason="no_memory")
        return SearchResult([], "no_memory")
    lj = local_judge if local_judge is not None else resolve_local_judge(cfg)
    if cfg.local_judge and lj is None:
        trace.emit("local_judge_unavailable", path=cfg.local_judge_path or "default")

    recent = _recent_dialogue(context, query, max_turns=3)
    cached_q = None
    if lj is not None and lj.embed_model and lj.embed_model == getattr(embedder, "model", ""):
        store.check_embed_model(getattr(embedder, "model", ""))
        cached_q = embedder.embed([query])[0]

    selected, res = select_categories(
        llm, db, query, cats, run_id, store.profile,
        recent_dialogue=recent,
        local_judge=lj, embedder=embedder, q_vec=cached_q, conf_threshold=cfg.local_judge_conf,
    )
    sel_src = "local" if str(res.raw).startswith("local_judge") else "llm"
    trace.emit("categories_selected", categories=selected, available=[c.name for c in cats],
               parse_ok=res.ok, judge_source=sel_src)
    if not selected and 0.0 < cfg.sel_fallback_sim <= 1.0:
        store.check_embed_model(getattr(embedder, "model", ""))
        if cached_q is None:
            cached_q = embedder.embed([query])[0]
        scored_cats: list[tuple[float, str]] = []
        for c in cats:
            vecs = [v for v in (c.embedding, chains[c.name][-1].embedding) if v is not None]
            best = max((cosine(cached_q, v) for v in vecs), default=0.0)
            if best >= cfg.sel_fallback_sim:
                scored_cats.append((best, c.name))
        if scored_cats:
            scored_cats.sort(key=lambda x: (-x[0], x[1]))
            picked = scored_cats[: max(1, cfg.sel_fallback_k)]
            selected = [name for _, name in picked]
            trace.emit("sel_rescue", categories=selected,
                       scores={name: round(sc, 4) for sc, name in picked},
                       threshold=cfg.sel_fallback_sim)
    if not selected:
        trace.emit("stop_reason", reason="no_categories")
        return SearchResult([], "no_categories")

    if cfg.mode == "newest_selected":
        nodes = [chains[c][-1] for c in selected]
        trace.emit("stop_reason", reason="newest_selected")
        return SearchResult(nodes, "newest_selected", selected, {n.node_id: "newest" for n in nodes})

    # ---- R2 + R4: starting context per selected chain (D2) -----------------
    # top-k versions by cosine similarity ∪ the newest version (current state).
    store.check_embed_model(getattr(embedder, "model", ""))
    q = cached_q if cached_q is not None else embedder.embed([query])[0]
    m_ret: list[Node] = []
    roles: dict[str, str] = {}
    for c in selected:
        chain = chains[c]
        scored = sorted(((cosine(q, n.embedding), n) for n in chain if n.embedding is not None),
                        key=lambda x: (-x[0], -x[1].version))
        score_of = {n.node_id: round(s, 4) for s, n in scored}
        start = [n for _, n in scored[:cfg.anchors_per_chain]]
        for n in start:
            roles[n.node_id] = "anchor"
        newest = chain[-1]
        if cfg.include_newest and newest.node_id not in roles:
            start.append(newest)
            roles[newest.node_id] = "newest"
        m_ret.extend(start)
        top = scored[0][1] if scored else newest
        trace.emit("anchor", category=c, node_id=top.node_id, score=score_of.get(top.node_id, 0.0),
                   scores=score_of,
                   start=[{"node_id": n.node_id, "reason": roles[n.node_id],
                           "score": score_of.get(n.node_id)} for n in order_nodes(start)])

    if cfg.expand == "none":
        trace.emit("stop_reason", reason="anchor_only")
        m_ret = order_nodes(m_ret, selected)
        return SearchResult(m_ret, "anchor_only", selected, roles)

    # ---- R5-R7: reflective expansion loop -----------------------------------
    visited = {n.node_id for n in m_ret}
    changed, stop = True, "t_max"
    stop_extra: dict = {}
    for step in range(1, cfg.t_max + 1):
        ordered = order_nodes(m_ret, selected)
        if cfg.sufficiency:
            if changed:  # memory unchanged since last check -> same answer; skip the call
                verdict, r = is_sufficient(
                    llm, db, query, ordered, run_id, store.profile,
                    local_judge=lj, embedder=embedder, q_vec=q, conf_threshold=cfg.local_judge_conf,
                )
                suf_src = "local" if str(r.raw).startswith("local_judge") else "llm"
                trace.emit("sufficiency", step=step, sufficient=verdict["sufficient"],
                           missing=verdict["missing"], parse_ok=r.ok, judge_source=suf_src,
                           memory=[n.node_id for n in ordered])
                if verdict["sufficient"]:
                    stop = "sufficient"
                    break
        elif len(m_ret) >= cfg.fixed_k:
            stop = "fixed_k"
            if step == 1:
                stop_extra["fixed_k_exceeded_at_start"] = True
            break

        cands = [n for n in _frontier(store, ordered, cfg.expand) if n.node_id not in visited]
        via = "neighbour"
        if not cands and cfg.shared_fallback:
            cands = [s for n in ordered for s in store.shared_links(n) if s.node_id not in visited]
            via = "shared"
            if cands:
                trace.emit("shared_jump", step=step, targets=[n.node_id for n in cands])
        cands = list({n.node_id: n for n in cands}.values())
        if not cands:
            stop = "exhausted"
            break

        changed = False
        for cand in cands:
            if not cfg.sufficiency and len(m_ret) >= cfg.fixed_k:
                break
            visited.add(cand.node_id)
            d, r = neighbour_helps(
                llm, db, query, order_nodes(m_ret, selected), cand, run_id, store.profile,
                local_judge=lj, embedder=embedder, q_vec=q, conf_threshold=cfg.local_judge_conf,
            )
            nbr_src = "local" if str(r.raw).startswith("local_judge") else "llm"
            trace.emit("expand", step=step, node_id=cand.node_id, via=via, added=d["add"],
                       reason=d["reason"], parse_ok=r.ok, judge_source=nbr_src)
            if d["add"]:
                m_ret.append(cand)
                roles[cand.node_id] = via
                changed = True
    trace.emit("stop_reason", reason=stop, **stop_extra)
    return SearchResult(order_nodes(m_ret, selected), stop, selected, roles)
