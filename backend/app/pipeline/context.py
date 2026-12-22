"""R8 de-duplication and R9/R10 context preparation."""
from __future__ import annotations

import re

from ..dialogue import USER, Turn, render_turns
from ..llm.base import cosine
from ..memory.models import Node
from ..prompts import render
from .updater import _norm, sentences

_CHAT_SESSION_RE = re.compile(r"^c(\d+)\.s(\d+)$")


def _session_sort_key(sid) -> tuple[int, int, int, str]:
    """Chronological sort key for numeric session ids (2 < 10) and 'c<chat>.s<n>' ids."""
    s = str(sid)
    if s.lstrip("-").isdigit():
        return (0, int(s), 0, "")
    m = _CHAT_SESSION_RE.match(s)
    if m:
        return (1, int(m.group(1)), int(m.group(2)), "")
    return (2, 0, 0, s)


def order_nodes(nodes: list[Node], category_order: list[str] | None = None) -> list[Node]:
    """Chain (chronological) order, grouped by category (selection order first)."""
    rank = {c: i for i, c in enumerate(category_order or [])}
    return sorted(nodes, key=lambda n: (rank.get(n.category, len(rank)), n.category, n.version))


def dedupe(nodes: list[Node], *, embedder=None, sim_threshold: float = 0.0) -> tuple[list[tuple[Node, str]], int]:
    """Remove exact and optional near-duplicate paraphrase sentences across retrieved nodes.

    Versions are cumulative, so newer nodes usually restate older ones. Ordering is
    newest session first (parsed numerically across categories), then highest version,
    so a newer session's v1 beats an older session's v2. When `embedder` is supplied and
    `0 < sim_threshold <= 1.0`, remaining sentences whose cosine similarity with an
    already-retained newer sentence meets `sim_threshold` are also dropped. Older nodes
    left empty are omitted. Returns ([(node, text_to_inject)] in chain order, removed_count).
    """
    seen: set[str] = set()
    kept_sents: dict[str, list[str]] = {}
    removed = 0
    ordered_desc = sorted(nodes, key=lambda n: (_session_sort_key(n.session_id), n.version), reverse=True)
    for n in ordered_desc:
        out: list[str] = []
        for s in sentences(n.text):
            k = _norm(s)
            if not k or k in seen:
                removed += 1
                continue
            seen.add(k)
            out.append(s)
        if out:
            kept_sents[n.node_id] = out

    if embedder is not None and 0.0 < sim_threshold <= 1.0:
        unique_sents: list[str] = []
        seen_raw: set[str] = set()
        for n in ordered_desc:
            for s in kept_sents.get(n.node_id, []):
                if s not in seen_raw:
                    seen_raw.add(s)
                    unique_sents.append(s)
        if len(unique_sents) >= 2:
            vecs = embedder.embed(unique_sents)
            vec_of = dict(zip(unique_sents, vecs))
            accepted_vecs = []
            filtered: dict[str, list[str]] = {}
            for n in ordered_desc:
                sents = kept_sents.get(n.node_id)
                if not sents:
                    continue
                node_out: list[str] = []
                for s in sents:
                    v = vec_of[s]
                    if accepted_vecs and max(cosine(v, av) for av in accepted_vecs) >= sim_threshold:
                        removed += 1
                        continue
                    accepted_vecs.append(v)
                    node_out.append(s)
                if node_out:
                    filtered[n.node_id] = node_out
            kept_sents = filtered

    kept = {nid: " ".join(sents) for nid, sents in kept_sents.items() if sents}
    return [(n, kept[n.node_id]) for n in nodes if n.node_id in kept], removed


def render_memory(items: list[tuple[Node, str]]) -> str:
    if not items:
        return "none"
    return "\n".join(f"[{n.category} v{n.version}] {t}" for n, t in items)


def build_prompt(memory_text: str, context: list[Turn]) -> str:
    """P_r: query + current dialogue + retrieved memory (spec §6.6)."""
    query, dialogue = "", context
    if context and context[-1].speaker == USER:
        query, dialogue = context[-1].text, context[:-1]
    return render("P_r", memory=memory_text,
                  dialogue=render_turns(dialogue) if dialogue else "(start of conversation)",
                  query=query)
