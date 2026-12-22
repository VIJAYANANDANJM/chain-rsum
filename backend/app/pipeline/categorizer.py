"""W3-W5: extract facts (P_cat), assign categories, merge or create by cosine vs γ."""
from __future__ import annotations

from dataclasses import dataclass

from ..dialogue import Session, render_turns
from ..llm.json_utils import JsonResult, chat_json
from ..memory.embedder import best_match, category_text
from ..memory.models import Category
from ..memory.store import MemoryStore
from ..prompts import render
from ..trace import Trace

PCAT_SCHEMA = '[{"category": "...", "speaker": "user|bot", "fact": "..."}]'
DESC_CHARS = 300


@dataclass
class Fact:
    category: str      # final category (after merge)
    speaker: str       # "user" | "bot"
    fact: str
    proposed: str = ""  # label the LLM proposed


def _items(parsed) -> list:
    """P_cat asks for a JSON array, but JSON mode forces an object on some providers,
    so accept an array or an object wrapping one array (e.g. {"facts": [...]})."""
    if isinstance(parsed, list):
        return parsed
    if isinstance(parsed, dict):
        lists = [v for v in parsed.values() if isinstance(v, list)]
        if len(lists) == 1:
            return lists[0]
        if {"category", "fact"} <= parsed.keys():
            return [parsed]
    raise ValueError("expected a JSON array of facts")


def validate_facts(parsed) -> list[Fact]:
    items = _items(parsed)
    facts = []
    for it in items:
        if not isinstance(it, dict):
            continue
        cat, fact = str(it.get("category", "")).strip(), str(it.get("fact", "")).strip()
        if not cat or not fact:
            continue
        sp = str(it.get("speaker", "user")).strip().lower()
        facts.append(Fact(category=cat, speaker="bot" if sp in ("bot", "assistant") else "user",
                          fact=fact, proposed=cat))
    if items and not facts:
        raise ValueError("no valid {category, fact} items")
    return facts


def render_categories(categories: list[Category]) -> str:
    if not categories:
        return "none"
    return "\n" + "\n".join(f"- {c.name}: {c.description}" for c in categories)


def extract_facts(llm, session: Session, categories: list[Category]) -> JsonResult:
    """P_cat with retry-once; fallback = no new facts (spec §8.4)."""
    prompt = render("P_cat", categories=render_categories(categories),
                    session=render_turns(session.turns))
    return chat_json(llm, [{"role": "user", "content": prompt}], validate=validate_facts,
                     fallback=[], schema_hint=PCAT_SCHEMA, purpose="P_cat",
                     json_mode=False)  # P_cat asks for an array; JSON mode rejects arrays


def assign_categories(facts: list[Fact], store: MemoryStore, embedder, gamma: float,
                      session_id, trace: Trace | None = None, *,
                      commit: bool = True, created_out: list[Category] | None = None) -> list[Fact]:
    """Map each proposed label to an existing category (exact or cosine >= γ) or create it.

    New categories are embedded as "name: example facts" and are themselves merge
    targets for later labels in the same session. When `commit=False`, new Category
    objects are appended to `created_out` instead of being written to SQLite immediately,
    so callers can persist them only after node updates and embeddings succeed.
    """
    existing = {c.name: c for c in store.categories()}
    lower = {n.lower(): n for n in existing}
    labels: dict[str, list[str]] = {}
    for f in facts:
        labels.setdefault(f.proposed, []).append(f.fact)

    mapping: dict[str, str] = {}
    new_labels = [l for l in labels if l.lower() not in lower]
    for l in labels:
        if l.lower() in lower:
            mapping[l] = lower[l.lower()]
            if trace:
                trace.emit("category_assigned", label=l, assigned_to=mapping[l], action="existing",
                           similarity=None, gamma=gamma)

    if new_labels:
        descs = {l: "; ".join(labels[l])[:DESC_CHARS] for l in new_labels}
        vecs = embedder.embed([category_text(l, descs[l]) for l in new_labels])
        candidates = {n: c.embedding for n, c in existing.items() if c.embedding is not None}
        for l, v in zip(new_labels, vecs):
            best, score = best_match(v, candidates)
            if best is not None and score >= gamma:
                mapping[l], action = best, "merged"
            else:
                cat = Category(l, descs[l], v, session_id)
                if commit:
                    store.add_category(cat)
                if created_out is not None:
                    created_out.append(cat)
                candidates[l] = v
                mapping[l], action = l, "created"
            if trace:
                trace.emit("category_assigned", label=l, assigned_to=mapping[l], action=action,
                           similarity=None if best is None else round(score, 4),
                           nearest=best, gamma=gamma)

    for f in facts:
        f.category = mapping[f.proposed]
    return facts
