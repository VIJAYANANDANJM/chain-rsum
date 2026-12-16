# Review 1 — demo guide (≈40% milestone)

Branch `review-1` / tag `v0.4-review1`. This guide covers what is done, how to start the app, the demo order, and
what to say about results and next steps. Setup details are in `README.md` → *Run the web app*.

---

## 1. What is done (Phases 0–4b, ≈42% of the planned work)

| Phase | Delivered |
|---|---|
| 0 Setup | Repo hygiene, keys kept out of git, provider layer for Groq / Gemini / Ollama / OpenAI-compatible APIs, response cache, rate limiting, JSON retry-and-fallback, judge-decision logging |
| 1 Rsum baseline | Paper-faithful Rsum (Algorithm 1, prompts from Tables 1–2), MSC + CareCall loaders, F1/BLEU, resumable benchmark runner |
| 2 Write path | ChainRsum memory store: categories, append-only versioned chains, γ-merge (calibrated), per-category recursive summaries, write trace |
| 3 Read path | Reflective search: category selection → similarity anchor → sufficiency check → neighbour expansion → shared-node jump → de-duplication; ablation variants V1–V11 |
| 4a Backend API | FastAPI + streaming (SSE), local accounts, Live/Lab profiles, automatic memory writes, model registry |
| 4b Web UI | Live mode (chat list, model picker, streaming, "Memory used" chip, **My memory** page) and Lab mode (Compare, demo preset, End/Next session, Memory Inspector) |

Tests: **102 backend unit/API tests** (`cd backend && python -m pytest -q`), plus frontend type-check, lint and build.

---

## 2. Before the review (the day before)

1. Make sure `.env` has `GROQ_API_KEY` and `GOOGLE_API_KEY` (Gemini is needed for embeddings).
2. Start both servers (README → *Run the web app*) and **run the whole demo below once**. Replies are cached in
   `data/chainrsum.db`, so the Lab preset and questions are instant on the day and survive rate limits.
3. Keep a second model ready in the picker (e.g. `openai/gpt-oss-20b`) in case the main model hits its daily
   limit.

---

## 3. Demo order (≈10 minutes)

### Part 1 — Live mode: an assistant that remembers (3 min)
1. Log in, then **New chat**: *"Hi! I work as an analyst at a bank and I just became vegetarian."*
2. Click **New chat**. The notification *"Memory updated: Work v1, Diet v1"* appears: the first chat was saved
   automatically.
3. Ask: *"Any quick dinner idea for me?"* → a vegetarian suggestion. Open the **Memory used** chip: only the Diet
   memory was used.
4. Open **My memory**: topics, their current versions, where they came from, and the version history.

Point to make: memory is written **after** a session and kept as **versions**, so nothing is overwritten.

### Part 2 — Lab mode: Rsum (base paper) vs ChainRsum (3–4 min)
1. Switch to **Lab** → **Load demo: Health / Work**. Two sessions are written into both engines.
2. Open the **Chains** tab: each category is a chain (v1 → v2), and Rsum has one global summary above it.
3. Ask **B** *"What was my job before the promotion?"* in **Compare**: both answer "analyst". Open the
   **Retrieval trace**: category → anchor → *Enough memory? Yes* → stop, with only one node injected.
4. Ask **C** *"Hello, how are you?"*: ChainRsum injects **no memory** (category selection returns none). Rsum
   injects its whole summary (~290 tokens). This shows the targeted-reading advantage (limitation L4 in the
   report).

### Part 3 — An honest finding and the fix (2 min)
Ask **A** *"What should I cook tonight?"*. ChainRsum **may suggest meat**, while Rsum answers correctly.

- **Why:** the spec picks the starting node by cosine similarity, and here the older *Diet v1* scored slightly
  higher than *Diet v2*. The sufficiency check cannot know a newer version exists.
- **Approved fix (D2):** start from the top-k most similar versions **plus the newest version**, then run the same
  reflective loop. Also approved (D3): a grounding line so summaries do not invent details.
  See `docs/design/2026-12-02_retrieval-and-hierarchy-update.md`.
- **Next extension (D4):** dynamic hierarchical categories (topics split into subtopics as they grow).

---

## 4. Numbers you can quote (all from saved runs)

| Item | Result |
|---|---|
| γ calibration (Gemini embeddings) | spec's γ = 0.5 → 50% of category pairs judged correctly; tuned γ = 0.64 → 88% |
| Pilot benchmark, MSC session 5, 9 dialogs, `gpt-oss-120b` | Rsum F1 9.29 (95% CI 7.41–11.06) vs context-only 8.42 (6.69–10.38); the difference is **not significant** at this size |
| Why F1 is lower than the paper's 20.48 | the model writes ~200-word replies vs ~24-word human references; the paper used gpt-3.5 |
| Free-tier constraint | Groq allows ~200k tokens/day per model, so full benchmarks are scheduled for Phase 7 with a quota plan |

---

## 5. Remaining work (after Review 1, on branch `develop`)

| Phase | Work |
|---|---|
| D2 + D3 | anchor fix (top-k + newest) and grounded summaries |
| 4c | Write trace / Rsum / Stats inspector tabs, Cached replay toggle, Docker |
| 4d | dynamic hierarchical categories |
| 5 | evaluation harness (LoCoMo loader, BERTScore, LLM judge, Eval page) |
| 6 | demo polish |
| 7 | all experiments: main comparison, ablations, γ/K/k sweeps, memory audit, cost analysis, report |
