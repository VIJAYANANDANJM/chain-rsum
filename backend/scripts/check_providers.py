"""Check that configured providers work for ChainRsum: chat, JSON mode, embeddings.

Usage (from backend/):
    python -m scripts.check_providers                    # every provider with a key
    python -m scripts.check_providers --provider groq --model openai/gpt-oss-120b
    python -m scripts.check_providers --list             # just print live model lists

Always bypasses the response cache. Never prints API keys. Exit code 1 on failure.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from app.config import get_settings
from app.db import Database
from app.llm.base import LLMError, cosine
from app.llm.factory import ModelNotAvailable, make_embedder, make_llm
from app.llm.json_utils import chat_json

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

OK, FAIL, SKIP = "PASS", "FAIL", "SKIP"


def configured_chat_providers() -> list[str]:
    s = get_settings()
    out = []
    if s.groq_api_key.get_secret_value():
        out.append("groq")
    if s.google_api_key.get_secret_value():
        out.append("gemini")
    if s.openai_compat_base_url:
        out.append("openai_compat")
    return out


def check_chat(provider: str, model: str | None, mem: Database) -> list[tuple[str, str, str]]:
    rows = []
    try:
        llm = make_llm(provider, model, db=mem)
    except (ModelNotAvailable, LLMError, ValueError) as e:
        return [(f"{provider}: select model", FAIL, str(e))]
    rows.append((f"{provider}: model", OK, llm.model))

    # 1. Plain chat at temperature 0.
    try:
        r = llm.chat([{"role": "user", "content": "Reply with exactly the word: CONNECTED"}],
                     temperature=0.0, use_cache=False)
        good = "CONNECTED" in r.text.upper()
        rows.append((f"{provider}: chat", OK if good else FAIL,
                     f"{r.text[:40]!r} in {r.latency_s:.2f}s, {r.prompt_tokens}+{r.completion_tokens} tok"))
    except LLMError as e:
        rows.append((f"{provider}: chat", FAIL, str(e)))
        return rows

    # 2. JSON mode with a ChainRsum-shaped decision (P_cat-style extraction).
    msgs = [{"role": "user", "content": (
        "Extract durable facts about the user and return ONLY a JSON object of the form "
        '{"facts": [{"category": "...", "speaker": "user", "fact": "..."}]}.\n'
        "[Session] User: I became vegetarian last month and I got promoted to manager.")}]

    def validate(x):
        facts = x["facts"]
        if not isinstance(facts, list) or not facts or not all("category" in f and "fact" in f for f in facts):
            raise ValueError("bad facts list")
        return facts

    llm.enabled = False  # bypass cache for the check
    t0 = time.perf_counter()
    jr = chat_json(llm, msgs, validate=validate, fallback=[], schema_hint='{"facts": [...]}')
    rows.append((f"{provider}: json", OK if jr.ok else FAIL,
                 f"{len(jr.value)} facts, attempts={jr.attempts}, {time.perf_counter() - t0:.2f}s"
                 + ("" if jr.ok else f" | {jr.error}")))
    return rows


def check_embed(provider: str | None, model: str | None, mem: Database) -> list[tuple[str, str, str]]:
    try:
        emb = make_embedder(provider, model, db=mem)
    except (ModelNotAvailable, LLMError, ValueError, ImportError) as e:
        return [("embeddings: select model", FAIL, str(e))]
    texts = ["The user became vegetarian and avoids meat.",
             "What should I cook for dinner tonight? Something meat-free.",
             "The user works as a bank manager."]
    try:
        t0 = time.perf_counter()
        v = emb.embed(texts)
    except LLMError as e:
        return [(f"embeddings ({emb.provider}/{emb.model})", FAIL, str(e))]
    diet_q, diet_work = cosine(v[0], v[1]), cosine(v[0], v[2])
    sane = diet_q > diet_work
    return [
        (f"embeddings ({emb.provider}/{emb.model})", OK,
         f"dim={v.shape[1]}, {time.perf_counter() - t0:.2f}s"),
        ("embeddings: similarity sanity", OK if sane else FAIL,
         f"cos(diet, dinner)={diet_q:.3f} > cos(diet, work)={diet_work:.3f}"),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", help="chat provider (default: all with keys)")
    ap.add_argument("--model", help="chat model id (default: LLM_MODEL or auto)")
    ap.add_argument("--embed-provider")
    ap.add_argument("--embed-model")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--list", action="store_true", help="print live model lists and exit")
    a = ap.parse_args()

    s = get_settings()
    mem = Database(":memory:")
    providers = [a.provider] if a.provider else configured_chat_providers()
    if not providers:
        print("No provider keys found. Copy .env.example to .env and add a key.")
        return 1

    if a.list:
        for p in providers:
            try:
                llm = make_llm(p, "", db=mem)
                print(f"\n{p} chat models (auto-pick: {llm.model}):")
                for m in llm.list_models():
                    print("  ", m)
            except Exception as e:  # noqa: BLE001
                print(f"{p}: {e}")
        if s.google_api_key.get_secret_value():
            emb = make_embedder("gemini", "", db=mem)
            print(f"\ngemini embedding models (auto-pick: {emb.model}):")
            for m in emb.inner.list_models():
                print("  ", m)
        return 0

    rows: list[tuple[str, str, str]] = []
    for p in providers:
        model = a.model if a.model is not None else (s.llm_model if p == s.llm_provider else "")
        rows += check_chat(p, model, mem)
    if not a.no_embed:
        rows += check_embed(a.embed_provider, a.embed_model, mem)

    width = max(len(r[0]) for r in rows)
    print()
    for name, status, detail in rows:
        print(f"  [{status}] {name.ljust(width)}  {detail}")
    failed = [r for r in rows if r[1] == FAIL]
    print(f"\n{'ALL CHECKS PASSED' if not failed else f'{len(failed)} CHECK(S) FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
