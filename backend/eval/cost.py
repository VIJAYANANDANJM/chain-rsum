"""Rough LLM token and call estimator for an evaluation run (before spending quota).

Heuristics: per-call prompt sizes are approximated from actual session/context text;
completions use fixed upper-bound estimates. Ignores response cache hits and LLM judge.
"""
from __future__ import annotations

from typing import Sequence

from app.dialogue import approx_tokens, render_turns

GROQ_TPD, GROQ_RPD = 200_000, 1_000  # free tier per model (2026-12)


def _engine_cost(name: str, samples: Sequence, max_targets: int = 0) -> tuple[int, int]:
    base = name.split(":")[0]
    calls = 0.0
    tokens = 0.0
    for s in samples:
        sess_tok = [approx_tokens(render_turns(x.turns)) for x in s.past_sessions]
        # ---- write path
        if base == "rsum":
            calls += len(sess_tok)
            tokens += sum(t + 400 + 300 + 350 for t in sess_tok)
        elif base == "chainrsum":
            calls += 4 * len(sess_tok)  # P_cat + ~3 P_m (+ occasional P_split)
            tokens += sum(t + 300 + 250 + 3 * (350 + 150) for t in sess_tok)
        elif base == "flat_rag":
            calls += len(sess_tok)  # optional single fact-extraction pass or chunking
            tokens += sum(t + 200 + 200 for t in sess_tok)
        # context_only and bm25 use 0 LLM write calls

        history = sum(sess_tok)
        targets = s.targets()
        if max_targets and max_targets > 0:
            targets = targets[:max_targets]
        for tg in targets:
            ctx = approx_tokens(render_turns(tg.context))
            if base == "rsum":
                calls += 1
                tokens += 400 + ctx + 350 + 300
            elif base == "context_only":
                calls += 1
                tokens += history + ctx + 150 + 300
            elif base in ("bm25", "flat_rag"):
                calls += 1
                tokens += 5 * 30 + ctx + 250 + 300
            else:  # chainrsum: P_sel + P_suf (+ P_nbr) + P_r
                calls += 3.5
                tokens += 4 * (200 + ctx) + 3 * 150 + 300 + 300
    return int(calls), int(tokens)


def estimate(samples: Sequence, engines: list[str], task: str = "", max_targets: int = 0) -> dict:
    """Estimate total LLM calls, approximate tokens, and free-tier Groq days."""
    del task  # kept optional for callers passing dataset label
    per = {e: _engine_cost(e, samples, max_targets=max_targets) for e in engines}
    calls = sum(c for c, _ in per.values())
    tokens = sum(t for _, t in per.values())
    n_items = sum(
        len(s.targets()[:max_targets] if (max_targets and max_targets > 0) else s.targets())
        for s in samples
    )
    return {
        "samples": len(samples),
        "items": n_items,
        "per_engine": {e: {"calls": c, "tokens": t} for e, (c, t) in per.items()},
        "calls": calls,
        "tokens": tokens,
        "groq_days": round(max(tokens / GROQ_TPD, calls / GROQ_RPD), 1) if samples else 0.0,
    }


def format_estimate(est: dict) -> str:
    lines = [f"Estimate (rough): {est['samples']} samples, {est['items']} items per engine"]
    for e, v in est["per_engine"].items():
        lines.append(f"  {e:<20} ~{v['calls']:>6} calls  ~{v['tokens']:>9,} tokens")
    lines.append(
        f"  total                ~{est['calls']:>6} calls  ~{est['tokens']:>9,} tokens  "
        f"≈ {est['groq_days']} days of one Groq free-tier model (200k tokens/day, 1000 requests/day)"
    )
    return "\n".join(lines)

