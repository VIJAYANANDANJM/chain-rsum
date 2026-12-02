# Final demo guide

For the presenter at the final review. Branch `develop` (merged into `main` at the end). Setup is in `README.md`
→ *Run the web app* (or *Docker*). Results and numbers come from Phase 7 (`docs/` report); this guide is only about
showing the system working.

---

## 1. The day before

1. `.env` has `GROQ_API_KEY` and `GOOGLE_API_KEY` (Gemini is needed for embeddings).
2. Warm the cache: from `backend/` run

   ```
   ../.venv/Scripts/python -m scripts.warm_demo
   ```

   It loads every Lab preset with a temporary user, asks each preset's questions in **Compare** in order, then deletes
   the user. Only the cached LLM/embedding replies stay in `data/chainrsum.db`. Then check that everything is cached
   (no quota, no network):

   ```
   ../.venv/Scripts/python -m scripts.warm_demo --check
   ```

   It must end with `all presets OK (fully cached)`.
3. Start the app (dev servers or `docker compose up`) and create the demo account.
4. Keep a second model ready in the picker (e.g. `openai/gpt-oss-20b`) in case the main model hits its daily limit.

**Rule for the day:** in Lab, switch **Cached replay** on, keep the default model, and ask the preset questions
**exactly as written below, in the same order, in the chat the preset opens**. The dialogue so far is part of each
prompt, so a different order or wording is a cache miss (Cached replay then shows "…this answer is not in the
cache yet" instead of calling the API; switch the toggle off to answer live).

---

## 2. Demo order (≈15 minutes)

### Part 1 — Live mode: an assistant that remembers (3 min)
Live answers are not cached, so this part uses the API (a few calls).

1. Log in. The empty chat shows the 3-step onboarding.
2. *"Hi! I work as an analyst at a bank and I just became vegetarian."*
3. Click **New chat**. The toast *"Memory updated: …"* appears: the first chat was saved to memory automatically.
4. Ask *"Any quick dinner idea for me?"* → a vegetarian suggestion. Open the **Memory used** chip.
5. Open **My memory**: topics, current version, history, and the chat each version came from.

Point to make: memory is written **after** a session and kept as **versions**; nothing is overwritten.

### Part 2 — Lab: Health / Work (spec §7 worked example) (4 min)
Lab → **Load a demo** → *Health / Work (changing facts)*, Cached replay on.

1. **Chains** tab: each topic is a chain of versions (v1 → v2); Rsum's single summary is in the **Rsum** tab.
2. Ask, in order:
   - **A** *"What should I cook tonight?"* → both vegetarian. ChainRsum reads Diet v1 + v2 (~58 tokens): the
     start context is the most similar versions **plus the newest** (fix D2), so the old "eats meat" version can
     no longer win alone. Rsum injects its whole summary (288 tokens).
   - **B** *"What was my job before the promotion?"* → both "analyst at the bank". ChainRsum reads Occupation
     v1 + v2 (~46 tokens). **Trace** tab: select → start context → *Enough memory? Yes* → answer.
   - **C** *"Hello, how are you?"* → ChainRsum: *"Select categories: none needed"*, **0 memory tokens**; Rsum
     still injects 288 tokens. **Stats** tab shows the totals.

### Part 3 — Lab: Job history (older versions matter) (3 min)
**Load a demo** → *Job history (many changes)*. Four sessions: Infosys Chennai → startup Bangalore → lead engineer →
Google Hyderabad.

Ask in order: **Q1** *"Where do I work now?"*, **Q2** *"What was my very first job?"*, **Q3** *"Which city did I live
in before Hyderabad?"*, **Q4** *"Which language am I learning?"*

What the warmed run shows (`gpt-oss-120b`):

| Question | Rsum | ChainRsum |
|---|---|---|
| Q1 now | ✓ Google, Hyderabad | ✓ (Work v2 + v4, ~114 tokens) |
| Q2 first job | ✗ *"I don't have a record of your very first job"* | ✓ junior analyst at Infosys, Chennai (Work v4) |
| Q3 previous city | ✓ Bangalore | ✓ Bangalore |
| Q4 language | ✓ Japanese | ✗ *"I don't have any record"*; category selection chose no topic |

Points to make:
- Q2: Rsum rewrote its single summary four times and compressed the first job away. ChainRsum's Work chain keeps
  every version (Chains tab: v1 → v4), so the history is still there.
- Q4 is an honest miss: the fact is in *Hobbies v2*, but P_sel judged that no memory was needed. Category
  selection errors are measured in Phase 7 (retrieval analysis). Rsum wins here because it injects everything.
- Also visible in the Writes tab: the new label *Location* was merged into *Work* by the γ similarity rule.

### Part 4 — Lab: Care calls, topics that split (real data) (3 min)
**Load a demo** → *Care calls: health over 4 calls*. CareCall dialogue #0 (needs the dataset downloaded).

1. **Writes** tab: at session 4 the Health chain is full (6 sentences) and P_split splits it into
   *Diabetes Management*, *General Health Behaviors* and *Healthcare Interaction* (design update D4).
2. **Chains** tab: the tree; the old Health chain (v1–v4) is kept as history, marked as split.
3. Ask in order:
   - **Q1** *"How am I managing my diabetes?"* → ChainRsum reads only *Health › Diabetes Management* (~49 tokens):
     walking, yeojoo. Rsum injects 407 tokens.
   - **Q2** *"Did I visit the hospital recently?"* → ChainRsum ✓ yes, before the call (*Healthcare Interaction*,
     ~22 tokens). Rsum ✗ *"no record of a recent hospital visit"*.
   - **Q3** *"What are my plans for today?"* → both: a walk in the back mountain (ChainRsum: Plan v1–v3).

### Part 5 — Evaluation page (2 min)
Lab → **Evaluation**: datasets, engines and variants, **Estimate** (calls, tokens, free-tier days) and saved runs with
F1 / BLEU and 95% bootstrap confidence intervals. Final numbers: see the Phase 7 report.

---

## 3. If something goes wrong

| Problem | What to do |
|---|---|
| "…this answer is not in the cache yet" | A question was reworded or asked out of order. Turn Cached replay off (uses the API) or reload the preset and ask in order. |
| "Daily limit reached" | Pick the second model in the picker (Cached replay works only with the model used for warming). |
| Gemini 503 / slow first call | Embeddings cold start; wait ~30 s and retry. |
| Page error | The error screen has a **Reload** button; chats and memory are stored on the server. |
