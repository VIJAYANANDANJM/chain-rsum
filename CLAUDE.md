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
  app/presets.py         demo presets (health_work, long_life_changes, job_history, carecall_health)
  app/prompts/           *.txt templates (${var}); rsum_memory/rsum_response = paper Tables 1-2,
                         context_only/bm25_response = Appendix B, P_split (D4), judge_*.txt
  app/engines/           base.py (MemoryEngine, Retrieval, Reply), rsum.py,
                         baselines.py (context_only, bm25, flat_rag),
                         chainrsum.py (ChainRsumEngine); make_engine("chainrsum:V4") / "bm25:5" / "flat_rag:3"
  app/memory/            models.py (Category tree fields + Node), store.py (MemoryStore: append-only
                         chains, D4 status/parent/checked_version, bidirectional shared_links),
                         embedder.py (category_text, best_match)
  app/pipeline/          config.py (ChainRsumConfig + VARIANTS V1..V11, V9-SPEC, V9-FLAT, V9-LOCAL, V10-EXACT),
                         categorizer.py (P_cat + active-leaf γ-merge), hierarchy.py (D4 split/merge),
                         updater.py (P_m + rule-based delta), writer.py (write_session = W1-W8 + semantic links),
                         judge.py (P_sel/P_suf/P_nbr via judge_json or DistilledJudge),
                         local_judge.py (judge_log extraction, NumPy logistic distillation, confidence gating),
                         searcher.py (R2-R7 + P_sel safety net + local judge routing),
                         context.py (exact + semantic dedupe R8, render_memory, build_prompt P_r)
  app/llm/               provider abstraction
    base.py              LLMClient / EmbedClient protocols, ChatResult, LLMError, cosine
    openai_compat.py     generic OpenAI-style client (groq.py, ollama.py subclass it)
    gemini.py            Gemini chat + batch embeddings (key in header, never in URL)
    local_embed.py       optional sentence-transformers embedder
    retry.py             per-provider RPM limiter + retry/backoff (429/5xx, Retry-After)
    cache.py             CachedLLM / CachedEmbedder (SQLite) + metering + replay_only()
    meter.py             nested `metered()` scopes: calls, cached calls, tokens, latency
    json_utils.py        parse_json (fences, <think>), chat_json: retry once -> fallback
    judge_log.py         judge_json(): every P_sel/P_suf/P_nbr call logged to judge_log
    factory.py           make_llm / make_embedder; models checked against live lists
  app/services/          appdb.py (users/profiles/chats/messages/write_logs tables), auth.py (argon2 + cookie),
                         models.py (ModelRegistry: cached model lists, client pool, quota/unavailable flags),
                         chats.py (ChatService: Live/Lab chats, streaming Compare, replay, write_logs, stats, presets),
                         evals.py (EvalService: background benchmark runner, cost estimate, progress, CSV)
  app/api/               routes.py (all /api routes including /write-logs, /stats, /eval/*), deps.py
  app/main.py            create_app() + idle sweeper; `uvicorn app.main:app`
  scripts/               check_providers.py, demo_scenario.py, write_demo.py, calibrate_gamma.py,
                         generate_probes.py, warm_demo.py, distill_judge.py
  eval/datasets/         msc.py, carecall.py, locomo.py, probes.py -> DialogueSample(past_sessions, current, targets())
  eval/probes/           changing_facts_v1.json (40 conversations / 160 questions), specs.py, REVIEW.md
  eval/annotations.py    structured ground-truth schemas (retrieval, factual, hallucination, knowledge updates)
  eval/metrics.py        Token F1, BLEU-1/2, QA EM/contains/abstention, Recall@K, MRR, NDCG@K, Factual P/R/F1,
                         Hallucination Rate, Knowledge Update Acc, optional bertscore_f1
  eval/stats.py          paired t-test (exact Student-t p-value), 95% t-CI, paired bootstrap CI, cluster bootstrap_ci
  eval/cost.py           token/call cost estimator prior to spending quota
  eval/judge.py          LLM-as-judge CLI (single, pairwise, qa, audit) -> judge_summary.json
  eval/report.py         consolidated summary.json, report.md, predictions.csv
  eval/runner.py         resumable unified CLI + background runner -> data/runs/<run_id>/
  tests/
frontend/                Vite + React 19 + TS + Tailwind 4
  src/index.css          ALL theme colours (CSS variables, light + dark)
  src/lib/               api.ts (fetch + SSE reader), types.ts, util.ts, graphUtils.ts
  src/components/        Shell, Sidebar, Conversation, Composer, ModelPicker, MemoryChip, Inspector,
                         InspectorTabs (Writes/Stats), ChainGraph, RsumGraph, CompareWorkspace, ReplayBar,
                         NodeInspectorPanel, ImportLiveModal, EvalPage, ErrorBoundary, MyMemory, AuthPage, ui
  vite.config.ts         /api proxy -> $CHAINRSUM_API (default http://127.0.0.1:8000)
data/                    git-ignored: sqlite db, datasets, runs
```
Completed Review 2 additions (no Docker yet): D4 dynamic hierarchical categories, full Lab UI (`Writes`/`Stats` tabs, `Cached replay`, `EvalPage`, `ErrorBoundary`, `job_history` + `carecall_health` presets, `warm_demo.py`), `BM25Engine`, `FlatRAGEngine` dense baseline, Changing-Facts 160-Q probe suite, `LoCoMo` + research-grade metrics (`Recall@K`, `MRR`, `NDCG@K`, `Factual P/R/F1`, `Hallucination Rate`, `KUA`, paired stats), `eval/cost.py`, `eval/judge.py`, semantic deduplication, semantic cross-category `shared_with` links, and `P_sel` cosine safety net. Docker packaging is intentionally deferred.
Raw datasets live in `data/raw/{msc,carecall,locomo}/` (download URLs in each loader's docstring).

## Commands (run from `backend/`, venv at repo root `.venv`)
- Install: `python -m venv ../.venv && ../.venv/Scripts/pip install -r requirements.txt`
- Tests: `../.venv/Scripts/python -m pytest -q`
- Provider check: `../.venv/Scripts/python -m scripts.check_providers` (`--list` for live models)
- Demo scenario: `../.venv/Scripts/python -m scripts.demo_scenario --engines rsum,chainrsum[,context_only] [--style chat]` (prints read trace)
- Write path demo: `../.venv/Scripts/python -m scripts.write_demo [--dataset carecall --index 0] [--gamma 0.64]`
- γ calibration (embeddings only): `../.venv/Scripts/python -m scripts.calibrate_gamma`
- Benchmark: `../.venv/Scripts/python -m eval.runner --dataset msc --session 5 --n 20 --engines rsum,chainrsum,bm25:5,flat_rag [--style chat] [--max-targets K] [--estimate] [--run-id ID]` (same run id resumes)
- LLM judge: `../.venv/Scripts/python -m eval.judge --run-id ID --mode single|pairwise|qa|audit [--a chainrsum --b rsum]`
- Warm demo cache: `../.venv/Scripts/python -m scripts.warm_demo [--presets health_work] [--check]`
- Distill local judge: `../.venv/Scripts/python -m scripts.distill_judge [--no-embed] [--export-jsonl PATH]`
- Set `PYTHONIOENCODING=utf-8` on Windows when piping output (emoji in model replies).
- Web app: `cd backend && ../.venv/Scripts/python -m uvicorn app.main:app --reload --port 8000` + `cd frontend && npm run dev` (http://localhost:5173, proxies /api). Frontend checks: `npx tsc -b && npx eslint . && npm run build`.
- Docker: intentionally deferred for now (Review 2 focuses on core features & evaluation).

## Configuration
`.env` at repo root (git-ignored; `.env.example` lists names). Current verified choice:
`LLM_PROVIDER=groq`, `LLM_MODEL=openai/gpt-oss-120b`, `EMBED_PROVIDER=gemini`, `EMBED_MODEL=gemini-embedding-001` (3072-d).
`gemini-3.8-flash` also works (candidate eval judge, different from generator). Never hard-code model ids in engine code; empty model = auto-pick from live list.
The chat/decision provider+model is selectable per request (`make_llm(provider, model)`; UI dropdown in Phase 4, plan §4). The embedding model is NOT user-selectable: one fixed model for all vectors (re-embed everything if it changes).

## Conventions
- All LLM calls go through `make_llm()` → `CachedLLM.chat(..., purpose=...)`; temperature 0 for decisions and generation.
- Write path: facts are assigned to an existing active category by exact name (or routed via active leaves), else merged if cosine(name+example facts) >= γ, else a new chain (deferred until update + embedding succeed so failures leave no orphan categories). Within-category dedupe and exact same-session `shared_with` links use `_norm()`, augmented by semantic cross-category `shared_with` linking when node embedding cosine >= `shared_link_sim` (0.78). `P_m` retries once if output exceeds `K` sentences. When D4 `hierarchy=True`, full chains trigger `maybe_split()` (`P_split`) into subtopics and small similar siblings merge via `maybe_merge()`. `MemoryStore.shared_links()` traverses both forward and reverse cross-session links. `store.check_embed_model()` rejects mismatched embedding models loudly.
- Read path: P_sel ([] = no memory unless rescued by `sel_fallback_sim` cosine safety net, logging `sel_rescue`) -> top-k similar ∪ newest per selected chain (default k=2; V9-SPEC uses top-1 only) -> loop {P_suf; if NO expand neighbours (P_nbr per candidate, tree-aware across splits); if chains exhausted follow `shared_with`} -> exact + semantic `dedupe` (`semantic_dedupe_sim=0.88`, `V10-EXACT` disables semantic pass, `V10` disables all dedupe) -> P_r with only retrieved nodes.
- Variants (spec §9.4 + D2 + D4): V1 latest_all, V2 all_nodes, V4 newest_selected, V6 start context only, V7 older-only expansion, V8 no shared jump, V9 = full (default), V10 no dedupe, V10-EXACT exact dedupe only, V11 fixed_k=4 instead of P_suf, V9-SPEC original top-1 anchor only, V9-FLAT flat categories (`hierarchy=False`), V9-LOCAL confidence-gated distilled local judge (`local_judge=True, local_judge_conf=0.55`), V9-LOCAL-PURE 100% local judge (`local_judge_conf=0.0`). Baselines: `rsum`, `bm25[:k]`, `flat_rag[:k]`, `context_only`.
- Trace events (read): categories_selected, anchor{score}, sufficiency{step, sufficient, missing}, expand{node_id, via, added, reason}, shared_jump, stop_reason, dedupe, memory_injected, response.
- JSON mode: P_sel and P_cat answer with JSON arrays, which Groq's JSON mode rejects (HTTP 400), so they run with `json_mode=False` (tolerant parser + retry); P_suf/P_nbr use JSON mode.
- Web app: SSE events from POST /chats/{id}/messages: user_message, trace{engine,...}, token{engine,text}, reply{engine,message}, error{engine,message,daily,model_status}, done. Memory session ids are `c<chat_id>.s<n>`; only messages after `chats.written_upto_id` are written.
- Decision calls use `chat_json` (JSON mode, retry once restating schema, then caller's safe fallback). Read-path judge calls (P_sel, P_suf, P_nbr) must use `judge_json` so they are logged.
- Prompts live verbatim in `app/prompts/*.txt` (spec §6; Rsum Tables 1–2; deviations: `P_m.txt` step 4 speaker-separation & step 5 D3 grounding line, `P_cat.txt` speaker/noun clarity, `P_sel.txt` recent dialogue context, `P_r.txt` role/grounding rules), never inline in code; placeholders `${name}`.
- Engines: `write(session)` after a session, `respond(context)` per user turn; all LLM calls pass `purpose=` for metering; final response call goes through `MemoryEngine._response_messages()` so the response style is identical across engines.
- Eval protocol: evaluation session = session 5; past sessions 1–4 written to memory first. MSC: Speaker 1 = user, Speaker 2 = assistant, only Speaker 2 turns are targets (paper scored both speakers). CareCall: system = assistant.
- Response style: `paper` (default, verbatim prompts) vs `chat` (adds prompts/style_chat.txt as a system message to every engine). Always report which one.
- Secrets: never print, log, commit, or send keys to the browser. Error messages must not include URLs/headers with keys.
- Git: feature branches (`chore/…`, `feat/…`), commit per feature, stacked on each other. Nothing is merged into `main` until the user merges everything at the end. Review 1 gets a frozen branch + tag `review-1` (plan §6c).
- UI naming: modes are "Live" and "Lab"; the cached-demo switch is the "Cached replay" toggle (never "Live/Replay").

## Key decisions (why)
- Free APIs behind one abstraction: no budget; providers/models drift, so models are verified live.
- SQLite + numpy vectors (no FAISS): chains are small; one file is easy to ship in Docker.
- LLM response cache keyed on (provider, model, messages, params): free-tier quota + reproducible runs + demo Replay.
- No training now; judge_log from day one so a local judge can be distilled later (summarizer stays an API LLM).
- Reflective search (P_suf + P_nbr expansion + shared jump) is the core contribution and must stay in the main system (user, 2026-12-02). Fixed-context reading is only the V11 ablation.
- Approved 2026-12-02 (docs/design note): D2 read starts from top-k similar ∪ newest version per chain (implemented with default `k=2`); D3 grounded P_m line ("use only… do not add details"; Rsum prompts stay verbatim — implemented in `app/prompts/P_m.txt` step 5); D4 dynamic hierarchical categories = implemented on `review2`/`review3` (`hierarchy.py`, `V9-FLAT` keeps flat categories for ablation).

## Known issues
- Gemini lists models that 404 for new users (e.g. `gemini-2.5-flash`); first `gemini-3.8-flash` call can take ~45 s (cold start). Check with `check_providers` before trusting a model.
- `gemini-embedding-001` cosine scores are compressed: same-topic category pairs 0.61–0.75, different-topic 0.56–0.67. Spec's γ=0.5 merges everything (50% pair accuracy); default γ=0.64 (88%). Overlap remains, so P_cat's "reuse existing category" instruction is the first line of defence; re-tune in the Phase 6 sweep.
- gpt-oss with the verbatim paper prompts writes ~200-word Markdown replies vs ~24-word MSC references, roughly halving F1/BLEU; `--style chat` fixes length. Paper numbers came from gpt-3.5-turbo-0301.
- Health/Work preset: with gpt-oss-120b, Rsum's rewritten memory kept "analyst ... promoted to manager", so Rsum answers question B correctly (2 short sessions don't trigger overwrite loss). Plan expected Rsum to fail B — open question for the user.
- Groq free tier per model: observed rolling **100 requests/day (RPD)** cap on free-tier models (plus TPM limits). Daily-cap 429s are detected (`LLMError.daily`); the runner waits up to `--quota-wait-hours`, the app should fail fast. For larger runs, use `openai_compat` (e.g. Kaggle vLLM `Qwen/Qwen2.5-14B-Instruct-AWQ`; see `.env.example`).
- **Anchor can pick an outdated version** (pre-D2 live check 2026-12-02): for "What should I cook tonight?" ChainRsum anchored Diet v1 (meat) over v2 (vegetarian) by cosine, P_suf accepted it, and it suggested steak; Rsum answered correctly. **Fix implemented (D2):** `anchors_per_chain=2`, `include_newest=True` (`config.py`, `searcher.py`); old single-anchor behavior preserved as `V9-SPEC`. Re-run live A/B/C check to confirm.
- **P_m adds unstated details** (fabrication): e.g. "bank analyst" became "assesses credit risk, prepares reports, supervises a team". **Fix implemented (D3):** step 5 grounding line in `app/prompts/P_m.txt`; quantitative audit pending Phase 7.
- **Subtopic crowding:** flat categories absorb subtopics (CareCall: Diet/Appetite/Activity merged into Health). **Implemented fix:** D4 dynamic hierarchical categories (`hierarchy.py`); `V9-FLAT` keeps flat categories for ablation.
- Rule-based `delta` is often the whole new text because P_m rephrases everything.
- `write_chat()` does **not** advance `written_upto_id` / `session_count` if `P_cat` fails (`parse_ok=False`) or `P_m` skips a category due to `LLMError` (marks `write_status='error'` with `incomplete`/`partial` details so messages can be retried). `delete_memory()` wipes profile memory and `judge_log`, while shared local `llm_cache`/`embed_cache` rows are kept for quota/reproducibility.
- Only Python 3.13 installed locally; code targets ≥3.11 (Docker image will be 3.11).

## Status
- Phase order (plan §6, §6c, §6d): 0 setup, 1 Rsum, 2 write path, 3 read path, 4a backend API, 4b core UI, **★ Review 1 (~40%): freeze branch + tag `review-1`**, 4c full UI + Docker, 4d dynamic hierarchical categories, 5 eval harness (build only), 6 demo polish, **7 all metric runs + analysis + report**. Phases 0-6 are verified by unit tests and functional checks only.
- Done (Review 1 + Review 2 + Review 3): Phases 0-6 code complete plus **Distilled Local Judge** (`local_judge.py`, `scripts/distill_judge.py`, `V9-LOCAL`, `V9-LOCAL-PURE`, `EvalPage` distill panel) trained directly from `judge_log` with confidence gating so `P_sel`/`P_suf`/`P_nbr` can run locally with 0 remote judge API calls (`P_r` only). Full backend pytest suite and frontend `tsc -b`/`eslint`/`vite build` passing cleanly. Docker deferred; live Phase 7 multi-dataset runs pending quota execution.
