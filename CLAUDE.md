# ChainRsum — working notes for Claude

## Purpose
Final-year project (Anna University CSE). Two long-term dialogue memory engines behind one app:
**Rsum** (paper-faithful baseline: one global summary, rewritten each session, fully injected) and
**ChainRsum** (ours: per-category chains of versioned summary nodes + similarity-anchored,
bidirectional, self-reflective retrieval). Plus a web UI with two modes — **Live** (real assistant: ChainRsum only,
persistent per-user memory, chats in the sidebar, auto memory write) and **Lab** (Rsum, ChainRsum variants, Compare,
Memory Inspector, presets, Eval; sandbox profiles) — and an eval harness.

## Sources of truth (outside this repo)
- Build plan: `../Plans_Contexts/ChainRsum_Build_Plan.md` (scope, phases, decisions — do not change unless the user approves; keep in sync if they do).
- Spec: `../Zeroth_Review/context.md/ChainRsum_Project_Context.md` (algorithms §4, prompts §6, worked example §7, ablations §9.4).
- Base paper text: `../Zeroth_Review/scratch_paper_text.txt` (Rsum prompts: Tables 1–2 ≈ line 262; Appendix B ≈ line 1150).
- Architecture diagram step ids (W1–W8, R1–R12, E1–E6): `../Zeroth_Review/Architecture Diagram/ChainRsum_Architecture_final.png`.
- Design updates (approved deviations from the spec): `docs/design/` — read `2026-12-02_retrieval-and-hierarchy-update.md` before touching the read path, P_m or categories.

## Layout (current)
```
backend/
  app/config.py          pydantic-settings, reads ../.env
  app/db.py              SQLite helper (process-wide write lock, shared :memory:); tables llm_cache, embed_cache, judge_log
  app/dialogue.py        Turn/Session (speakers "user"/"assistant"), render_turns, approx_tokens
  app/trace.py           Trace: structured events for UI + eval logs
  app/presets.py         demo presets (health_work = spec §7)
  app/prompts/           *.txt templates (${var}); rsum_memory/rsum_response = paper Tables 1-2,
                         context_only = Table B.12, style_chat = optional short-reply system msg
  app/engines/           base.py (MemoryEngine, Retrieval, Reply), rsum.py, baselines.py (context_only),
                         chainrsum.py (ChainRsumEngine); make_engine("chainrsum:V4") selects a variant
  app/memory/            models.py (Category, Node), store.py (MemoryStore: append-only chains per profile,
                         tables categories/nodes/engine_state), embedder.py (category_text, best_match)
  app/pipeline/          config.py (ChainRsumConfig + VARIANTS V1..V11), categorizer.py (P_cat + γ-merge),
                         updater.py (P_m + rule-based delta), writer.py (write_session = W1-W8),
                         judge.py (P_sel/P_suf/P_nbr via judge_json), searcher.py (search = R2-R7),
                         hierarchy.py (D4: maybe_split / maybe_merge / resolve; prompt P_split.txt),
                         context.py (dedupe R8, render_memory, build_prompt P_r)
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
  app/services/          appdb.py (users/profiles/chats/messages tables), auth.py (argon2 + token cookie),
                         models.py (ModelRegistry: cached model lists, client pool, quota/unavailable flags),
                         chats.py (ChatService: Live/Lab chats, streaming send/Compare, auto memory write, presets)
  app/api/               routes.py (all /api routes), deps.py (current_user, SSE encoding, error mapping)
  app/main.py            create_app() + idle sweeper; `uvicorn app.main:app`
  scripts/check_providers.py, demo_scenario.py, write_demo.py, calibrate_gamma.py
  eval/datasets/         msc.py, carecall.py -> DialogueSample(past_sessions, current, targets())
  eval/metrics.py        F1, BLEU-1/2 (x100)
  eval/runner.py         resumable runs -> data/runs/<run_id>/{config.json,predictions.jsonl,memories.jsonl,summary.json}
  tests/
frontend/                Vite + React 19 + TS + Tailwind 4
  src/index.css          ALL theme colours (CSS variables, light + dark)
  src/lib/               api.ts (fetch + SSE reader), types.ts, util.ts
  src/components/        Shell (state), Sidebar, Conversation, Composer, ModelPicker, MemoryChip,
                         Inspector + InspectorTabs (Trace, Chains, Rsum, Writes, Stats), MyMemory (Live), AuthPage, ui
  Dockerfile, nginx.conf multi-stage build -> nginx (serves dist, proxies /api)
docker-compose.yml       backend + frontend; backend/Dockerfile (python:3.11-slim, /data volume, healthcheck)
  vite.config.ts         /api proxy -> $CHAINRSUM_API (default http://127.0.0.1:8000)
data/                    git-ignored: sqlite db, datasets, runs
```
Planned: 4c (My memory page, Write trace/Rsum/Stats tabs, Cached replay, Docker), BM25 baseline, LoCoMo loader, BERTScore/LLM judge, Eval page.
Raw datasets live in `data/raw/{msc,carecall,locomo}/` (download URLs in each loader's docstring).

## Commands (run from `backend/`, venv at repo root `.venv`)
- Install: `python -m venv ../.venv && ../.venv/Scripts/pip install -r requirements.txt`
- Tests: `../.venv/Scripts/python -m pytest -q`
- Provider check: `../.venv/Scripts/python -m scripts.check_providers` (`--list` for live models)
- Demo scenario: `../.venv/Scripts/python -m scripts.demo_scenario --engines rsum,chainrsum[,context_only] [--style chat]` (prints read trace)
- Write path demo: `../.venv/Scripts/python -m scripts.write_demo [--dataset carecall --index 0] [--gamma 0.64]`
- γ calibration (embeddings only): `../.venv/Scripts/python -m scripts.calibrate_gamma`
- Benchmark: `../.venv/Scripts/python -m eval.runner --dataset msc --session 5 --n 20 --engines rsum,chainrsum,chainrsum:V4 [--style chat] [--max-targets K] [--run-id ID]` (same run id resumes)
- Set `PYTHONIOENCODING=utf-8` on Windows when piping output (emoji in model replies).
- Web app: `cd backend && ../.venv/Scripts/python -m uvicorn app.main:app --reload --port 8000` + `cd frontend && npm run dev` (http://localhost:5173, proxies /api). Frontend checks: `npx tsc -b && npx eslint src && npm run build`.
- Docker: `docker compose up --build` → http://localhost:3000 (nginx serves the app, proxies /api to `backend:8000` with buffering off for SSE; data in `./data` → `/data`, override `CHAINRSUM_DATA` / `CHAINRSUM_PORT`). Validate with `docker compose config --quiet`.

## Configuration
`.env` at repo root (git-ignored; `.env.example` lists names). Current verified choice:
`LLM_PROVIDER=groq`, `LLM_MODEL=openai/gpt-oss-120b`, `EMBED_PROVIDER=gemini`, `EMBED_MODEL=gemini-embedding-001` (3072-d).
`gemini-3.8-flash` also works (candidate eval judge, different from generator). Never hard-code model ids in engine code; empty model = auto-pick from live list.
The chat/decision provider+model is selectable per request (`make_llm(provider, model)`; UI dropdown in Phase 4, plan §4). The embedding model is NOT user-selectable: one fixed model for all vectors (re-embed everything if it changes).

## Conventions
- All LLM calls go through `make_llm()` → `CachedLLM.chat(..., purpose=...)`; temperature 0 for decisions and generation.
- Write path: facts are assigned to an active category by exact name (or unambiguous subtopic leaf name), a label naming a split/merged category is routed to its best active subtopic / merge target, else merged if cosine(name+example facts) >= γ, else a new top-level chain. Nodes are only ever appended (`MemoryStore.append` assigns version); categories without new facts get no node.
- Hierarchy (D4): subtopics are categories named by path with SEP " › " (`Health › Sleep`), columns parent/status/merged_into/checked_version. After a write, a full chain (≥ K sentences or ≥ 90 words, depth < 3, cooldown 2 versions) is checked with P_split; children's v1 = parent's own sentences; parent status "split" keeps history. Only active leaves are shown to P_cat/P_sel; `neighbors()` follows the tree. Variant V9-FLAT disables it.
- Read path: P_sel ([] = no memory) -> start context per selected chain = top-k cosine ∪ newest (roles anchor/newest) -> loop {P_suf; if NO expand neighbours (P_nbr per candidate); if chains exhausted follow shared_with} -> dedupe -> P_r with only retrieved nodes. Stop reasons: sufficient, exhausted, t_max, fixed_k, anchor_only, no_categories, no_memory. Fallbacks: P_sel -> all categories, P_suf -> NO, P_nbr -> don't add.
- Variants (spec §9.4, adapted by D2): V1 latest_all, V2 all_nodes, V4 newest_selected, V6 start context only (no loop), V7 older-only expansion, V8 no shared jump, V9 = full (default: top-2 ∪ newest + reflective loop), V9-SPEC = spec original start (top-1, no newest), V10 no dedupe, V11 expansion without P_suf up to 4 nodes. V0 = engine `rsum`. Tests of loop mechanics use V9-SPEC.
- Trace events (read): categories_selected, anchor{score}, sufficiency{step, sufficient, missing}, expand{node_id, via, added, reason}, shared_jump, stop_reason, dedupe, memory_injected, response.
- JSON mode: P_sel and P_cat answer with JSON arrays, which Groq's JSON mode rejects (HTTP 400), so they run with `json_mode=False` (tolerant parser + retry); P_suf/P_nbr use JSON mode.
- Cached replay (Lab): `replay: true` on send / end / preset load sets `app.llm.cache.replay_only` in the worker thread; a cache miss raises LLMError(REPLAY_MISS) instead of calling the provider. Every memory write is stored in `write_logs` (deleted with "Delete my memory").
- Web app: SSE events from POST /chats/{id}/messages: user_message, trace{engine,...}, token{engine,text}, reply{engine,message}, error{engine,message,daily,model_status}, done. Memory session ids are `c<chat_id>.s<n>`; only messages after `chats.written_upto_id` are written.
- Decision calls use `chat_json` (JSON mode, retry once restating schema, then caller's safe fallback). Read-path judge calls (P_sel, P_suf, P_nbr) must use `judge_json` so they are logged.
- Prompts live verbatim in `app/prompts/*.txt` (spec §6; Rsum Tables 1–2), never inline in code; placeholders `${name}`.
- Engines: `write(session)` after a session, `respond(context)` per user turn; all LLM calls pass `purpose=` for metering; final response call goes through `MemoryEngine._response_messages()` so the response style is identical across engines.
- Eval protocol: evaluation session = session 5; past sessions 1–4 written to memory first. MSC: Speaker 1 = user, Speaker 2 = assistant, only Speaker 2 turns are targets (paper scored both speakers). CareCall: system = assistant.
- Response style: `paper` (default, verbatim prompts) vs `chat` (adds prompts/style_chat.txt as a system message to every engine). Always report which one.
- Secrets: never print, log, commit, or send keys to the browser. Error messages must not include URLs/headers with keys. Never run `docker compose config` without `--quiet` (it prints the resolved .env with the keys).
- Git: work on branch **`develop`** (all remaining phases), one commit per feature. `review-1` (tag `v0.4-review1`) is frozen for Review 1 — never commit to it. The user merges `review-1` into `main` for Review 1 and `develop` into `main` at the end. Older `chore/…`/`feat/phase…` branches are history only.
- UI naming: modes are "Live" and "Lab"; the cached-demo switch is the "Cached replay" toggle (never "Live/Replay").

## Key decisions (why)
- Free APIs behind one abstraction: no budget; providers/models drift, so models are verified live.
- SQLite + numpy vectors (no FAISS): chains are small; one file is easy to ship in Docker.
- LLM response cache keyed on (provider, model, messages, params): free-tier quota + reproducible runs + demo Replay.
- No training now; judge_log from day one so a local judge can be distilled later (summarizer stays an API LLM).
- Reflective search (P_suf + P_nbr expansion + shared jump) is the core contribution and must stay in the main system (user, 2026-12-02). Fixed-context reading is only the V11 ablation.
- Approved 2026-12-02 (docs/design note): D2 read starts from top-k similar ∪ newest version per chain (**implemented, k=2**); D3 grounded P_m line ("use only… do not add details"; Rsum prompts stay verbatim; **implemented**); D4 dynamic hierarchical categories = Phase 4d.

## Known issues
- Gemini lists models that 404 for new users (e.g. `gemini-2.5-flash`); first `gemini-3.8-flash` call can take ~45 s (cold start). Check with `check_providers` before trusting a model.
- `gemini-embedding-001` cosine scores are compressed: same-topic category pairs 0.61–0.75, different-topic 0.56–0.67. Spec's γ=0.5 merges everything (50% pair accuracy); default γ=0.64 (88%). Overlap remains, so P_cat's "reuse existing category" instruction is the first line of defence; re-tune in the Phase 6 sweep.
- gpt-oss with the verbatim paper prompts writes ~200-word Markdown replies vs ~24-word MSC references, roughly halving F1/BLEU; `--style chat` fixes length. Paper numbers came from gpt-3.5-turbo-0301.
- Health/Work preset: with gpt-oss-120b, Rsum's rewritten memory kept "analyst ... promoted to manager", so Rsum answers question B correctly (2 short sessions don't trigger overwrite loss). Plan expected Rsum to fail B — open question for the user.
- Groq free tier per model: 1000 requests/day, 8000 tokens/min and **200k tokens/day** (≈100-130 replies/day). Daily-cap 429s are detected (`LLMError.daily`); the runner waits up to `--quota-wait-hours`, the app should fail fast.
- **Outdated anchor** (live check 2026-12-02, spec start): ChainRsum anchored Diet v1 (meat) over v2 (vegetarian) and suggested steak. Fixed by D2 on `develop`; still present on `review-1` and in variant V9-SPEC.
- **P_m adds unstated details** (fabrication), e.g. "bank analyst" → "assesses credit risk, supervises a team". D3 grounding line added on `develop`; effect to be measured in the Phase 7 memory audit.
- **Subtopic crowding:** flat categories absorb subtopics (CareCall: Diet/Appetite/Activity merged into Health). Addressed by D4 (Phase 4d); P_sel level-by-level selection for very large trees is not implemented.
- Rule-based `delta` is often the whole new text because P_m rephrases everything.
- `gemini-3.8-flash` chat can return 503 "high demand" for minutes; Groq is the default.
- Only Python 3.13 installed locally; code targets ≥3.11 (Docker image will be 3.11).

## Status
- Phase order (plan §6, §6c, §6d): 0 setup, 1 Rsum, 2 write path, 3 read path, 4a backend API, 4b core UI, **★ Review 1 (~40%): freeze branch + tag `review-1`**, 4c full UI + Docker, 4d dynamic hierarchical categories, 5 eval harness (build only), 6 demo polish, **7 all metric runs + analysis + report**. Phases 0-6 are verified by unit tests and functional checks only.
- Done: Phases 0-3, 4a (API, 102 backend tests) and 4b (UI) on stacked branches; current branch `feat/phase4-web-app`.
- Pulled forward from 4c at the user's request (2026-12-02): Live **My memory** page (topics, current version, history, saved time + source chat link, export, delete). Nodes now carry `created_at`.
- Live checks done 2026-12-02: write path on Health/Work and CareCall #0 (OK); A/B/C: Rsum A✓ B✓ C✓(injects all); ChainRsum A✗ (outdated anchor) B✓ C✓ (no memory).
- Design update approved 2026-12-02 (docs/design/2026-12-02_retrieval-and-hierarchy-update.md; plan §6d): D1 keep reflective loop, D2 top-k ∪ newest start, D3 grounded P_m, D4 hierarchical categories as Phase 4d.
- **Review 1 frozen 2026-12-02** on branch `review-1` / tag `v0.4-review1` (Phases 0-4b + My memory), before D2/D3; demo guide `docs/REVIEW1_DEMO.md`.
- D2 + D3 implemented on `develop`.
- Phase 4c done on `develop` (110 backend tests): Inspector tabs Rsum / Writes / Stats, Cached replay, Docker (images built and tested by the user on 2026-12-02).
- Phase 4d done on `develop` (124 backend tests): recursive split/merge, routing, tree-aware reading, tree UI in Chains tab and My memory, V9-FLAT. Live: CareCall #0 Health split into 3 subtopics at session 4.
- Next: Phase 5 (evaluation harness, build only), then 6, 7 — each only when the user says to start.
- Kept for Phase 7: pilot benchmark `data/runs/msc-s5-n10-paper-openai_gpt-oss-120b/` (9 dialogs, paper style; Rsum F1 9.29 vs context-only 8.42, not significant).
