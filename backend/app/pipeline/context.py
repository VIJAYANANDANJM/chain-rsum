"""R8 de-duplication and R9/R10 context preparation."""
from __future__ import annotations

from ..dialogue import USER, Turn, render_turns
from ..memory.models import Node
from ..prompts import render
from .updater import _norm, sentences


def order_nodes(nodes: list[Node], category_order: list[str] | None = None) -> list[Node]:
    """Chain (chronological) order, grouped by category (selection order first)."""
    rank = {c: i for i, c in enumerate(category_order or [])}
    return sorted(nodes, key=lambda n: (rank.get(n.category, len(rank)), n.category, n.version))


def dedupe(nodes: list[Node]) -> tuple[list[tuple[Node, str]], int]:
    """Remove sentences repeated across retrieved nodes.

    Versions are cumulative, so newer nodes usually restate older ones. The newest
    version keeps its full text; older versions keep only sentences not already
    said by a newer retrieved node. Older nodes left empty are dropped.
    Returns ([(node, text_to_inject)] in chain order, removed_sentence_count).
    """
    seen: set[str] = set()
    kept: dict[str, str] = {}
    removed = 0
    for n in sorted(nodes, key=lambda n: (n.version, str(n.session_id)), reverse=True):
        out = []
        for s in sentences(n.text):
            k = _norm(s)
            if k in seen:
                removed += 1
                continue
            seen.add(k)
            out.append(s)
        if out:
            kept[n.node_id] = " ".join(out)
    return [(n, kept[n.node_id]) for n in nodes if n.node_id in kept], removed


def render_memory(items: list[tuple[Node, str]]) -> str:
    if not items:
        return "none"
    # Label by category + version only: internal session ids ("c12.s1") differ per database,
    # which would make identical prompts miss the response cache (demo warm-up, replay).
    return "\n".join(f"[{n.category} v{n.version}] {t}" for n, t in items)


def build_prompt(memory_text: str, context: list[Turn]) -> str:
    """P_r: query + current dialogue + retrieved memory (spec §6.6)."""
    query, dialogue = "", context
    if context and context[-1].speaker == USER:
        query, dialogue = context[-1].text, context[:-1]
    return render("P_r", memory=memory_text,
                  dialogue=render_turns(dialogue) if dialogue else "(start of conversation)",
                  query=query)
