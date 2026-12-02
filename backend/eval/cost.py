"""Rough cost estimate for a run (before spending free-tier quota).

Heuristics from the live checks (gpt-oss-120b, reasoning low): per-call prompt sizes are
approximated from the actual session/context text; completions use fixed guesses. The
estimate ignores the response cache (re-runs are cheaper) and the LLM judge.
"""
from __future__ import annotations

from app.dialogue import approx_tokens, render_turns

GROQ_TPD, GROQ_RPD = 200_000, 1_000  # free tier per model (2026-12)


def _engine_cost(name: str, samples, task: str) -> tuple[int, int]:
    base = name.split(":")[0]
    calls = tokens = 0
    for s in samples:
        sess_tok = [approx_tokens(render_turns(x.turns)) for x in s.sessions]
        # ---- write path
        if base == "rsum":
            calls += len(sess_tok)
            tokens += sum(t + 400 + 300 + 350 for t in sess_tok)       # session + memory + prompt + output
        elif base == "chainrsum":
            calls += 4 * len(sess_tok)                                  # P_cat + ~3 P_m (+ rare P_split)
            tokens += sum(t + 300 + 250 + 3 * (350 + 150) for t in sess_tok)
        # context_only / bm25 write nothing with the LLM
        # ---- per item
        history = sum(sess_tok)
        for it in s.items:
            ctx = approx_tokens(render_turns(it.context))
            if base == "rsum":
                calls += 1
                tokens += 400 + ctx + 350 + 300
            elif base == "context_only":
                calls += 1
                tokens += history + ctx + 150 + 300
            elif base == "bm25":
                calls += 1
                tokens += 3 * 30 + ctx + 250 + 300
            else:  # chainrsum: P_sel + P_suf (+ some P_nbr) + P_r
                calls += 3.5
                tokens += 4 * (200 + ctx) + 3 * 150 + 300 + 300
    return int(calls), int(tokens)


def estimate(samples, engines: list[str], task: str) -> dict:
    per = {e: _engine_cost(e, samples, task) for e in engines}
    calls = sum(c for c, _ in per.values())
    tokens = sum(t for _, t in per.values())
    return {"samples": len(samples), "items": sum(len(s.items) for s in samples),
            "per_engine": {e: {"calls": c, "tokens": t} for e, (c, t) in per.items()},
            "calls": calls, "tokens": tokens,
            "groq_days": round(max(tokens / GROQ_TPD, calls / GROQ_RPD), 1)}


def format_estimate(est: dict) -> str:
    lines = [f"Estimate (rough): {est['samples']} samples, {est['items']} items per engine"]
    for e, v in est["per_engine"].items():
        lines.append(f"  {e:<20} ~{v['calls']:>6} calls  ~{v['tokens']:>9,} tokens")
    lines.append(f"  total                ~{est['calls']:>6} calls  ~{est['tokens']:>9,} tokens  "
                 f"≈ {est['groq_days']} days of one Groq free-tier model (200k tokens/day, 1000 requests/day)")
    return "\n".join(lines)
