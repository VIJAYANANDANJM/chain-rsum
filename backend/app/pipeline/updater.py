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


def update_category(llm, category: str, prev_text: str | None, facts, K: int) -> str:
    """M_new = LLM(M_prev, S_i^c, P_m). Raises LLMError on provider failure."""
    prompt = render("P_m", category=category, K=str(K), M_prev=prev_text or EMPTY,
                    facts=render_facts(facts))
    r = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, purpose="P_m")
    return strip_output_label(r.text)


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
