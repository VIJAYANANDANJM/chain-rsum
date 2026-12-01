# ChainRsum — working notes for Claude

## Purpose
Final-year project (Anna University CSE). Two long-term dialogue memory engines behind one app:
**Rsum** (paper-faithful baseline: one global summary, rewritten each session, fully injected) and
**ChainRsum** (ours: per-category chains of versioned summary nodes + similarity-anchored,
bidirectional, self-reflective retrieval). Plus a web UI (chat, Compare, Memory Inspector, Eval) and an eval harness.

## Sources of truth (outside this repo)
- Build plan: `../Plans_Contexts/ChainRsum_Build_Plan.md` (scope, phases, decisions — do not change unless the user approves; keep in sync if they do).
- Spec: `../Zeroth_Review/context.md/ChainRsum_Project_Context.md` (algorithms §4, prompts §6, worked example §7, ablations §9.4).
- Base paper text: `../Zeroth_Review/scratch_paper_text.txt` (Rsum prompts: Tables 1–2 ≈ line 262; Appendix B ≈ line 1150).
- Architecture diagram step ids (W1–W8, R1–R12, E1–E6): `../Zeroth_Review/Architecture Diagram/ChainRsum_Architecture_final.png`.

## Layout (current)
```
backend/
  app/config.py          pydantic-settings, reads ../.env
  app/db.py              SQLite helper; tables llm_cache, embed_cache, judge_log
  app/llm/               provider abstraction
    base.py              LLMClient / EmbedClient protocols, ChatResult, LLMError, cosine
    openai_compat.py     generic OpenAI-style client (groq.py, ollama.py subclass it)
    gemini.py            Gemini chat + batch embeddings (key in header, never in URL)
    local_embed.py       optional sentence-transformers embedder
    retry.py             per-provider RPM limiter + retry/backoff (429/5xx, Retry-After)
    cache.py             CachedLLM / CachedEmbedder (SQLite) + metering
    meter.py             nested `metered()` scopes: calls, cached calls, tokens, latency
    json_utils.py        parse_json (fences, <think>), chat_json: retry once -> fallback
    judge_log.py         judge_json(): every P_sel/P_suf/P_nbr call logged to judge_log
    factory.py           make_llm / make_embedder; models checked against live lists
  scripts/check_providers.py
  tests/
data/                    git-ignored: sqlite db, datasets, runs
```
Planned (per build plan §3): `app/memory/`, `app/engines/{rsum,chainrsum,baselines}.py`, `app/pipeline/`, `app/prompts/*.txt`, `app/trace.py`, `app/main.py`, `eval/`, `frontend/`, Dockerfiles.

## Commands (run from `backend/`, venv at repo root `.venv`)
- Install: `python -m venv ../.venv && ../.venv/Scripts/pip install -r requirements.txt`
- Tests: `../.venv/Scripts/python -m pytest -q`
- Provider check: `../.venv/Scripts/python -m scripts.check_providers` (`--list` for live models)
- Backend / frontend / eval / Docker: not built yet (Phase 4/5).

## Configuration
`.env` at repo root (git-ignored; `.env.example` lists names). Current verified choice:
`LLM_PROVIDER=groq`, `LLM_MODEL=openai/gpt-oss-120b`, `EMBED_PROVIDER=gemini`, `EMBED_MODEL=gemini-embedding-001` (3072-d).
`gemini-3.8-flash` also works (candidate eval judge, different from generator). Never hard-code model ids in engine code; empty model = auto-pick from live list.
The chat/decision provider+model is selectable per request (`make_llm(provider, model)`; UI dropdown in Phase 4, plan §4). The embedding model is NOT user-selectable: one fixed model for all vectors (re-embed everything if it changes).

## Conventions
- All LLM calls go through `make_llm()` → `CachedLLM.chat(..., purpose=...)`; temperature 0 for decisions and generation.
- Decision calls use `chat_json` (JSON mode, retry once restating schema, then caller's safe fallback). Read-path judge calls (P_sel, P_suf, P_nbr) must use `judge_json` so they are logged.
- Prompts will live verbatim in `app/prompts/*.txt` (spec §6; Rsum Tables 1–2), not inline in code.
- Secrets: never print, log, commit, or send keys to the browser. Error messages must not include URLs/headers with keys.
- Git: feature branches (`chore/…`, `feat/…`), commit per feature, no direct commits to `main`.

## Key decisions (why)
- Free APIs behind one abstraction: no budget; providers/models drift, so models are verified live.
- SQLite + numpy vectors (no FAISS): chains are small; one file is easy to ship in Docker.
- LLM response cache keyed on (provider, model, messages, params): free-tier quota + reproducible runs + demo Replay.
- No training now; judge_log from day one so a local judge can be distilled later (summarizer stays an API LLM).

## Known issues
- Gemini lists models that 404 for new users (e.g. `gemini-2.5-flash`); first `gemini-3.8-flash` call can take ~45 s (cold start). Check with `check_providers` before trusting a model.
- `gemini-embedding-001` cosine scores are compressed (unrelated texts ≈ 0.67, related ≈ 0.69). Spec's γ=0.5 would merge everything; γ must be tuned in Phase 2 (embed name + description).
- Only Python 3.13 installed locally; code targets ≥3.11 (Docker image will be 3.11).

## Status
- Phase 0 (setup, provider adapters, check_providers): done on branch `chore/phase0-setup`.
- Next: Phase 1 — verify dataset availability (MSC, CareCall, LoCoMo), then `RsumEngine` with paper prompts and a headless 20-dialog MSC run.
