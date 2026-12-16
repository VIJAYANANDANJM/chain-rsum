"""Prompt templates live as .txt files in this folder (one per prompt).

Placeholders use `${name}` (string.Template), so JSON braces in prompts need no
escaping. `render()` fails loudly on a missing variable.

Files:
  rsum_memory.txt    Rsum memory iteration, paper Table 1 (verbatim)
  rsum_response.txt  Rsum memory-based response, paper Table 2 (verbatim)
  context_only.txt   context-only LLM baseline, paper Table B.12 (verbatim)
  P_*.txt            ChainRsum prompts, spec §6. Deviation: P_m step 5 (grounding line) added by
                     design update D3 (docs/design/2026-12-02_retrieval-and-hierarchy-update.md)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from string import Template

PROMPT_DIR = Path(__file__).resolve().parent


@lru_cache
def load(name: str) -> Template:
    path = PROMPT_DIR / f"{name}.txt"
    return Template(path.read_text(encoding="utf-8").strip())


def render(name: str, **vars: str) -> str:
    return load(name).substitute(**vars)
