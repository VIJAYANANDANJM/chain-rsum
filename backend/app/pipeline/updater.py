"""W6: per-category recursive update (Rsum's recursion scoped to one chain), plus delta."""
from __future__ import annotations

import re
import string

from ..prompts import render

EMPTY = "none"
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_PUNCT = str.maketrans("", "", string.punctuation)


def render_facts(facts) -> str:
    return "\n".join(f"- ({f.speaker}) {f.fact}" for f in facts)


def update_category(llm, category: str, prev_text: str | None, facts, K: int,
                    *, grounded: bool = True) -> str:
    """M_new = LLM(M_prev, S_i^c, P_m). Raises LLMError on provider failure.

    `grounded=False` removes step 5 (D3 grounding line) for ablation comparisons only.
    """
    prompt = render("P_m", category=category, K=str(K), M_prev=prev_text or EMPTY,
                    facts=render_facts(facts))
    if not grounded:
        prompt = re.sub(r"\n5\. Use only information[^\n]*", "", prompt)
    r = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, purpose="P_m")
    return strip_output_label(r.text)


def enforce_k_cap(llm, category: str, text: str, K: int) -> tuple[str, bool]:
    """Retry once with a tightening instruction if a summary exceeds K sentences.

    Returns (final_text, retried). Never chops mid-thought so changed facts in later
    sentences are not silently dropped; callers record `over_k_cap` in the trace.
    """
    cur_count = len(sentences(text))
    if K <= 0 or cur_count <= K:
        return text, False
    prompt = (
        f"Compress the following memory for category {category} into at most {K} clear "
        "sentences. Keep every key current fact, any noted changes from older facts, and "
        "separate \"User:\" and \"Bot:\" prefixes when both speakers appear. "
        "Do not add any new details.\n"
        f"[Memory] {text}\n"
        "Output: [Updated Memory]"
    )
    r = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, purpose="P_m_compress")
    shortened = strip_output_label(r.text)
    if shortened and len(sentences(shortened)) < cur_count:
        return shortened, True
    return text, True


def strip_output_label(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^\s*(\*\*)?\[?updated memory\]?(\*\*)?\s*:?\s*", "", t, flags=re.IGNORECASE)
    return t.strip()


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text or "") if s.strip()]


def _norm(s: str) -> str:
    return " ".join(s.lower().translate(_PUNCT).split())


def compute_delta(prev_text: str | None, new_text: str) -> str:
    """Rule-based "what changed" note: sentences of the new version absent from the
    previous one (no extra LLM call; spec allows LLM or diff)."""
    if not prev_text or prev_text == EMPTY:
        return "initial version"
    old = {_norm(s) for s in sentences(prev_text)}
    added = [s for s in sentences(new_text) if _norm(s) not in old]
    return " ".join(added)[:400] if added else "no new sentences (rephrased)"
