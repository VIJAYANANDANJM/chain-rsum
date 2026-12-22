"""W3-W5: extract facts (P_cat), assign categories, merge or create by cosine vs γ."""
from __future__ import annotations

from dataclasses import dataclass

from ..dialogue import Session, render_turns
from ..llm.json_utils import JsonResult, chat_json
from ..memory.embedder import best_match, category_text
from ..memory.models import SEP, Category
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
    """Map each proposed label to an active (leaf) category, or create a new one.

    1. Exact name of an active category, or of a subtopic's last segment ("Sleep" for
       "Health › Sleep") when that is unambiguous -> existing.
    2. Name of a split or merged category -> routed to its best active subtopic (by the
       embedding of "label: facts") or to the category it merged into.
    3. Otherwise cosine("label: facts", active categories) >= γ -> merged; else a new
       top-level chain. New categories are merge targets for later labels in the session.

    When `commit=False`, new Category objects are appended to `created_out` instead of
    being written to SQLite immediately so failures leave no orphan empty categories.
    """
    from .hierarchy import resolve  # local import: hierarchy imports this module's peers

    active = {c.name: c for c in store.categories(active_only=True)}
    lower = {n.lower(): n for n in active}
    leaf_counts: dict[str, list[str]] = {}
    for n in active:
        leaf_counts.setdefault(n.split(SEP)[-1].lower(), []).append(n)
    leaf = {k: v[0] for k, v in leaf_counts.items() if len(v) == 1}
    inactive = {c.name.lower(): c.name for c in store.categories() if c.status != "active"}

    labels: dict[str, list[str]] = {}
    for f in facts:
        labels.setdefault(f.proposed, []).append(f.fact)

    mapping: dict[str, str] = {}
    to_embed: list[str] = []
    for l in labels:
        key = l.strip().lower()
        hit = lower.get(key) or leaf.get(key)
        if hit:
            mapping[l] = hit
            if trace:
                trace.emit("category_assigned", label=l, assigned_to=hit, action="existing",
                           similarity=None, gamma=gamma)
        else:
            to_embed.append(l)

    if to_embed:
        descs = {l: "; ".join(labels[l])[:DESC_CHARS] for l in to_embed}
        vecs = embedder.embed([category_text(l, descs[l]) for l in to_embed])
        candidates = {n: c.embedding for n, c in active.items() if c.embedding is not None}
        for l, v in zip(to_embed, vecs):
            key = l.strip().lower()
            if key in inactive:
                target = resolve(store, inactive[key], v)
                if target:
                    mapping[l] = target
                    if trace:
                        trace.emit("category_assigned", label=l, assigned_to=target, action="routed",
                                   similarity=None, gamma=gamma, via=inactive[key])
                    continue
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
