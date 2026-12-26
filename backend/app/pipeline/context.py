"""R8 de-duplication and R9/R10 context preparation."""
from __future__ import annotations

import re

from ..dialogue import USER, Turn, render_turns
from ..llm.base import cosine
from ..memory.models import Node
from ..prompts import render
from .updater import _norm, sentences

_CHAT_SESSION_RE = re.compile(r"^c(\d+)\.s(\d+)$")
_SPEAKER_LINE_RE = re.compile(r"^(user|bot|assistant)\s*:\s*", re.IGNORECASE)
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "and", "or", "for", "that", "with", "as",
    "by", "it", "its", "this", "these", "those", "they", "them", "their",
    "has", "have", "had", "do", "does", "did", "will", "would", "can", "could",
    "also", "very", "just", "some", "about", "from", "into", "who", "what",
    "user", "bot", "assistant",
})
_NEGATION_TOKENS = frozenset({
    "no", "not", "never", "none", "neither", "nor", "nothing", "nobody",
    "dont", "doesnt", "didnt", "wont", "wouldnt", "cant", "couldnt",
    "isnt", "arent", "wasnt", "werent", "hasnt", "havent", "hadnt", "without",
    "previously", "formerly", "used",
})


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


def _canonical_speaker(label: str) -> str:
    low = label.lower()
    if low in ("bot", "assistant"):
        return "bot"
    if low == "user":
        return "user"
    return ""


def _split_speaker_sentences(text: str) -> list[tuple[str, str, bool]]:
    """Split node text into (speaker_tag, sentence, had_explicit_prefix).

    Tracks active 'User:' / 'Bot:' line prefixes so continuation sentences on the
    same line inherit their speaker tag during dedupe and keep it if an earlier
    sentence on that line is dropped.
    """
    out: list[tuple[str, str, bool]] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _SPEAKER_LINE_RE.match(line)
        active_speaker = _canonical_speaker(m.group(1)) if m else ""
        for idx, sent in enumerate(sentences(line)):
            sm = _SPEAKER_LINE_RE.match(sent)
            if sm:
                active_speaker = _canonical_speaker(sm.group(1))
                out.append((active_speaker, sent, True))
            else:
                out.append((active_speaker, sent, idx == 0 and bool(m)))
    return out


def _content_tokens(sent: str) -> set[str]:
    cleaned = _SPEAKER_LINE_RE.sub("", sent)
    return {tok for tok in _norm(cleaned).split() if tok and tok not in _STOPWORDS}


def _guard_signature(sent: str) -> tuple[frozenset[str], frozenset[str]]:
    """Negation and numeric tokens must match before treating sentences as paraphrases."""
    toks = _norm(_SPEAKER_LINE_RE.sub("", sent)).split()
    negs = frozenset(t for t in toks if t in _NEGATION_TOKENS)
    nums = frozenset(t for t in toks if any(ch.isdigit() for ch in t))
    return (negs, nums)


def _format_kept(speaker: str, sent: str, had_prefix: bool, last_emitted_speaker: str) -> str:
    if speaker and not had_prefix and speaker != last_emitted_speaker:
        prefix = "User: " if speaker == "user" else "Bot: "
        return prefix + sent
    return sent


def dedupe(
    nodes: list[Node],
    *,
    mode: str = "exact",
    overlap_threshold: float = 0.70,
    embedder=None,
    embed_threshold: float = 0.85,
) -> tuple[list[tuple[Node, str]], int]:
    """Remove sentences repeated across retrieved nodes.

    Versions are cumulative, so newer nodes usually restate older ones. Ordering is
    newest session first (parsed numerically across categories), then highest version,
    so a newer session's v1 beats an older session's v2. Older nodes left empty are
    dropped. Returns ([(node, text_to_inject)] in chain order, removed_sentence_count).

    Modes:
      - "exact" (default): exact normalized sentence match (backward-compatible).
      - "overlap": exact match + content-token containment >= `overlap_threshold`
        (same speaker, matching negation/number guard, >= 3 content tokens).
      - "embed": exact match + cosine similarity >= `embed_threshold` using `embedder`
        (falls back to "exact" if `embedder` is None; same speaker & negation/number guard).
    """
    if mode not in ("exact", "overlap", "embed"):
        raise ValueError(f"unknown dedupe mode {mode!r}; expected 'exact', 'overlap', or 'embed'")
    eff_mode = "exact" if (mode == "embed" and embedder is None) else mode

    ordered_desc = sorted(
        nodes, key=lambda n: (_session_sort_key(n.session_id), n.version), reverse=True,
    )
    split_by_node = {n.node_id: _split_speaker_sentences(n.text) for n in ordered_desc}

    vec_map: dict[str, object] = {}
    if eff_mode == "embed":
        unique_keys: list[str] = []
        unique_texts: list[str] = []
        seen_t: set[str] = set()
        for n in ordered_desc:
            for sp, s, _ in split_by_node[n.node_id]:
                k = f"{sp}|{_norm(_SPEAKER_LINE_RE.sub('', s))}"
                if k not in seen_t:
                    seen_t.add(k)
                    unique_keys.append(k)
                    unique_texts.append(_SPEAKER_LINE_RE.sub("", s).strip() or s)
        if unique_texts:
            vecs = embedder.embed(unique_texts)
            vec_map = {k: v for k, v in zip(unique_keys, vecs)}

    seen_exact: set[str] = set()
    kept_meta: list[tuple[str, tuple[frozenset[str], frozenset[str]], set[str], object]] = []
    kept: dict[str, str] = {}
    removed = 0

    for n in ordered_desc:
        out: list[str] = []
        last_emitted_speaker = ""
        for sp, s, had_prefix in split_by_node[n.node_id]:
            body_norm = _norm(_SPEAKER_LINE_RE.sub("", s))
            full_norm = _norm(s)
            if full_norm in seen_exact:
                removed += 1
                continue

            is_dup = False
            sig = _guard_signature(s)
            toks: set[str] = set()
            vec = None

            if eff_mode == "overlap":
                toks = _content_tokens(s)
                if len(toks) >= 3:
                    for k_sp, k_sig, k_toks, _ in kept_meta:
                        if k_sp == sp and k_sig == sig and len(k_toks) >= 3:
                            if len(toks & k_toks) / len(toks) >= overlap_threshold:
                                is_dup = True
                                break
            elif eff_mode == "embed":
                ek = f"{sp}|{body_norm}"
                vec = vec_map.get(ek)
                if vec is not None:
                    for k_sp, k_sig, _, k_vec in kept_meta:
                        if k_sp == sp and k_sig == sig and k_vec is not None:
                            if cosine(vec, k_vec) >= embed_threshold:
                                is_dup = True
                                break

            if is_dup:
                removed += 1
                continue

            seen_exact.add(full_norm)
            if eff_mode in ("overlap", "embed"):
                kept_meta.append((sp, sig, toks, vec))
            emitted = _format_kept(sp, s, had_prefix, last_emitted_speaker)
            out.append(emitted)
            if sp:
                last_emitted_speaker = sp
        if out:
            kept[n.node_id] = " ".join(out)
    return [(n, kept[n.node_id]) for n in nodes if n.node_id in kept], removed


def render_memory(items: list[tuple[Node, str]]) -> str:
    if not items:
        return "none"
    return "\n".join(f"[{n.category} v{n.version}, session {n.session_id}] {t}" for n, t in items)


def build_prompt(memory_text: str, context: list[Turn]) -> str:
    """P_r: query + current dialogue + retrieved memory (spec §6.6)."""
    query, dialogue = "", context
    if context and context[-1].speaker == USER:
        query, dialogue = context[-1].text, context[:-1]
    return render("P_r", memory=memory_text,
                  dialogue=render_turns(dialogue) if dialogue else "(start of conversation)",
                  query=query)
