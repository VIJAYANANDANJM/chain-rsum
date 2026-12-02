"""Dynamic hierarchical categories (design update D4, Phase 4d).

A category whose newest version is full (>= K sentences, or >= split_min_words words,
since models often pack several facts into one long sentence) is checked for subtopics with
P_split. If the LLM finds 2-3 clearly different subtopics, each becomes a child category
("Health › Sleep") whose v1 is made from the parent's own sentences (no rewriting, so
nothing can be invented). The parent becomes "split": it keeps all its versions as
history but receives no new ones. The rule is recursive up to `max_depth`.

Guards: depth limit, size trigger (cap reached), cooldown between checks, and merges only
for tiny, very similar siblings (hysteresis against split/merge flip-flopping).
"""
from __future__ import annotations

import numpy as np

from ..llm.json_utils import chat_json
from ..memory.embedder import best_match, category_text
from ..memory.models import SEP, Category, Node
from ..memory.store import MemoryStore
from ..prompts import render
from ..trace import Trace
from .config import ChainRsumConfig
from .updater import sentences, update_category

SPLIT_SCHEMA = '{"split": true|false, "subtopics": [{"name": "...", "sentences": [1, 2]}]}'
NO_SPLIT = {"split": False, "subtopics": []}


def validate_split(parsed, n_sentences: int):
    """Clean P_split output. Returns {"split": bool, "subtopics": [{"name", "sentences"}]}.

    A split needs 2-3 named groups with valid 1-based sentence numbers. Sentences the
    model left out are added to the first group, duplicates are kept in their first group,
    and empty or duplicate-named groups are dropped. Fewer than 2 groups = no split.
    """
    if not isinstance(parsed, dict) or "split" not in parsed:
        raise ValueError("expected {split, subtopics}")
    if not parsed["split"]:
        return dict(NO_SPLIT)
    groups, seen_idx, seen_names = [], set(), set()
    for g in parsed.get("subtopics") or []:
        name = str(g.get("name", "")).replace("›", " ").strip()[:40]
        idxs = [int(i) for i in g.get("sentences") or [] if str(i).lstrip("-").isdigit()]
        idxs = [i for i in idxs if 1 <= i <= n_sentences and i not in seen_idx]
        if not name or name.lower() in seen_names or not idxs:
            continue
        seen_idx.update(idxs)
        seen_names.add(name.lower())
        groups.append({"name": name, "sentences": idxs})
    if len(groups) < 2:
        return dict(NO_SPLIT)
    groups = groups[:3]
    leftover = [i for i in range(1, n_sentences + 1) if i not in seen_idx]
    groups[0]["sentences"] += leftover
    for g in groups:
        g["sentences"].sort()
    return {"split": True, "subtopics": groups}


def resolve(store: MemoryStore, name: str, vec: np.ndarray | None = None) -> str | None:
    """Map a category name to the active leaf that should receive facts.

    merged -> follow merged_into; split -> descend to the most similar active child
    (by `vec`, else the first child). Returns None for unknown names.
    """
    cat = store.category(name)
    for _ in range(10):  # bounded walk
        if cat is None:
            return None
        if cat.status == "active":
            return cat.name
        if cat.status == "merged" and cat.merged_into:
            cat = store.category(cat.merged_into)
            continue
        kids = store.children(cat.name, active_only=False)
        kids = [k for k in kids if k.status != "merged"] or kids
        if not kids:
            return None
        if vec is not None:
            pick, _ = best_match(vec, {k.name: k.embedding for k in kids if k.embedding is not None})
            cat = store.category(pick) if pick else kids[0]
        else:
            cat = kids[0]
    return None


def maybe_split(store: MemoryStore, name: str, llm, embedder, cfg: ChainRsumConfig, session_id,
                trace: Trace) -> list[Node]:
    """Check one category after a write; split it into subtopics if the LLM agrees."""
    cat = store.category(name)
    if not cfg.hierarchy or cat is None or cat.status != "active" or cat.depth >= cfg.max_depth:
        return []
    newest = store.last_node(name)
    if newest is None:
        return []
    sents = sentences(newest.text)
    words = len(newest.text.split())
    if len(sents) < 2 or (len(sents) < cfg.K and words < cfg.split_min_words):
        return []  # not full yet (by sentences or by length): no crowding
    if cat.checked_version and newest.version - cat.checked_version < cfg.split_cooldown:
        return []  # asked recently; wait for more versions

    numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sents, 1))
    res = chat_json(llm, [{"role": "user", "content": render("P_split", category=name, sentences=numbered)}],
                    validate=lambda x: validate_split(x, len(sents)), fallback=dict(NO_SPLIT),
                    schema_hint=SPLIT_SCHEMA, purpose="P_split")
    store.set_checked(name, newest.version)
    decision = res.value
    trace.emit("split_check", category=name, version=newest.version, sentences=len(sents), words=words,
               split=decision["split"], parse_ok=res.ok,
               subtopics=[g["name"] for g in decision["subtopics"]])
    if not decision["split"]:
        return []

    groups = decision["subtopics"]
    texts = [" ".join(sents[i - 1] for i in g["sentences"]) for g in groups]
    names = [f"{name}{SEP}{g['name']}" for g in groups]
    # one embedding call: category texts + node texts
    vecs = embedder.embed([category_text(n, t[:300]) for n, t in zip(names, texts)] + texts)
    k = len(groups)
    nodes = []
    for i, (child, text) in enumerate(zip(names, texts)):
        store.add_category(Category(child, text[:300], vecs[i], session_id, parent=name,
                                    checked_version=1))
        nodes.append(store.append(Node(category=child, version=0, session_id=session_id, text=text,
                                       delta=f"split from {name} v{newest.version}",
                                       embedding=vecs[k + i], source_refs=[newest.node_id])))
    store.set_status(name, "split")
    trace.emit("category_split", category=name, version=newest.version, children=names,
               nodes=[n.node_id for n in nodes])
    for n in nodes:
        trace.emit("node_created", node_id=n.node_id, category=n.category, version=n.version,
                   session_id=session_id, text=n.text, delta=n.delta, shared_with=[])
    return nodes


def maybe_merge(store: MemoryStore, parent: str, llm, embedder, cfg: ChainRsumConfig, session_id,
                trace: Trace) -> Node | None:
    """Merge the most similar pair of tiny sibling subtopics under `parent`, if any."""
    if not cfg.hierarchy:
        return None
    sibs = [c for c in store.children(parent, active_only=True) if c.embedding is not None]
    candidates = []
    for i, a in enumerate(sibs):
        for b in sibs[i + 1:]:
            if str(a.created_session) == str(session_id) or str(b.created_session) == str(session_id):
                continue  # cooldown: never merge a subtopic created in this session
            la, lb = store.last_node(a.name), store.last_node(b.name)
            if not la or not lb:
                continue
            if max(len(sentences(la.text)), len(sentences(lb.text))) > cfg.merge_max_sentences:
                continue
            sim = float(np.dot(a.embedding, b.embedding) /
                        (np.linalg.norm(a.embedding) * np.linalg.norm(b.embedding) or 1.0))
            if sim >= cfg.merge_sim:
                candidates.append((sim, a, b, la, lb))
    if not candidates:
        return None
    sim, keep, gone, lk, lg = max(candidates, key=lambda x: x[0])

    class _F:  # minimal fact objects for the updater
        def __init__(self, text):
            self.speaker, self.fact = "user", text

    text = update_category(llm, keep.name, lk.text, [_F(s) for s in sentences(lg.text)], cfg.K)
    if not text:
        return None
    node = store.append(Node(category=keep.name, version=0, session_id=session_id, text=text,
                             delta=f"merged with {gone.name}", embedding=embedder.embed([text])[0],
                             source_refs=[lk.node_id, lg.node_id]))
    store.set_status(gone.name, "merged", merged_into=keep.name)
    trace.emit("category_merged", source=gone.name, into=keep.name, similarity=round(sim, 4),
               node_id=node.node_id)
    return node
