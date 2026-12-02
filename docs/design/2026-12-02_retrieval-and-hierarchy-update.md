# Design update — 2 Dec 2026: anchor fix, grounded summaries, dynamic hierarchical categories

**Status:** approved by the project owner on 2026-12-02. **D2 and D3 are implemented** on branch `develop`
(k = 2 by default). D4 is planned as Phase 4d.
**Related:** build plan §6 and §6d (`Plans_Contexts/ChainRsum_Build_Plan.md`), spec §4.4 and §6
(`Zeroth_Review/context.md/ChainRsum_Project_Context.md`).

---

## 1. Why this update

During the Phase 4 live checks (Groq `openai/gpt-oss-120b`, Gemini `gemini-embedding-001`) we ran the spec's
Health/Work example (spec §7) through both engines.

| Question | Rsum (paper baseline) | ChainRsum (spec algorithm) |
|---|---|---|
| A "What should I cook tonight?" | correct (vegetarian dish) | **wrong: suggested steak** |
| B "What was my job before the promotion?" | correct (analyst) | correct (analyst), from Work v2 alone |
| C "Hello, how are you?" | correct, but injected the whole memory (~290 tokens) | correct, no memory injected |

The memory itself was stored correctly:

```
Diet v1 (session 1): "The user consumes meat, primarily steak or chicken, on an almost daily basis…"
Diet v2 (session 2): "The user was previously a regular consumer of meat… now vegetarian…"
```

What went wrong was **reading**:

1. Category selection chose `Diet` (correct).
2. The spec picks the **anchor** as the version with the highest cosine similarity to the question. "Cook
   tonight" scored **0.60 against v1**, higher than against v2. Similarity measures *topic*, not *which version
   is current*. v1 is short and full of food words, while v2 spends many words on the change itself.
3. The sufficiency judge (`P_suf`) saw only v1, had no way to know a newer version existed, and said
   "sufficient". Expansion never ran.

A second problem showed up in the write path: the per-category summary prompt `P_m` **adds details that were
never said**. For example, "bank analyst" became "assesses credit risk, prepares reports, supervises a team".
This is the "fabricated facts" error type that Rsum itself reports (Table 6).

A third concern came from the CareCall data: one category absorbs many subtopics. In CareCall dialogue #0,
`Diet`, `Appetite` and `Activity` were merged into `Health` (cosine 0.64–0.71 ≥ γ), so one 6-sentence chain had
to hold diabetes, exercise, diet, appetite and a hospital visit.

---

## 2. Decisions

### D1. Reflective search stays the core contribution
The read path keeps its reflective loop: sufficiency check (`P_suf`), bidirectional neighbour expansion (`P_nbr`)
and shared-node jump. A simpler "fixed top-k straight into the reply" pipeline is **not** the main system. It
remains only as an ablation (V11) so the report can measure what reflection adds.

### D2. Starting context = top-k most similar versions + the newest version
For every selected category, the read path no longer starts from a single similarity anchor. It starts from:

```
start(c) = top-k versions of chain c by cosine similarity to the query
           ∪ { newest version of chain c }
```

sorted oldest → newest and labelled with category, version and session. The reflective loop then runs exactly as
before: `P_suf` → expand with `P_nbr` → shared-node jump → stop (sufficient / exhausted / T_max).

```
question → P_sel (pick categories; [] = no memory)
         → per category: top-k similar ∪ newest           ← starting context (changed)
         → P_suf "enough?" ── yes → dedupe → P_r reply
                           └─ no  → expand older/newer versions (P_nbr)
                                    → shared-node jump if chains are exhausted
                                    → check again (until sufficient / exhausted / T_max)
```

Why:
- The **newest version always carries the current state**, which fixes question A for chains of any length.
- **Top-k by similarity** brings in related older versions, which helps history questions (B-type).
- **No extra LLM calls:** similarity and "newest" are computed locally. Token cost rises only by the extra
  versions, and sentence de-duplication removes repeated text.
- It stays faithful to the spec's own tuning note (§8.2: "Anchors per chain: 1, test top-2").

**k:** default **k = 2** (with newest), set via `ChainRsumConfig.anchors_per_chain`; Phase 7 sweeps k ∈ {1, 2, 3}.
`include_newest` switches the newest-version rule on or off.

Trace changes: the `anchor` event lists every starting node with its reason (`similar` / `newest`). The Inspector
shows them as "anchor" and "newest" badges.

### D3. Grounded per-category summaries (`P_m`)
Add one instruction to **our** `P_m` prompt:

> Use only information from the previous memory and the new facts; do not add details.

Rsum's prompts stay **verbatim from the paper**, so the baseline remains faithful. This is documented as a
deliberate deviation from the spec's `P_m` text, and the memory audit in Phase 7 (fabricated / incorrect /
missing) will check whether it helps.

### D4. Dynamic hierarchical categories (recursive split / merge) — new Phase 4d
Categories become a **tree that grows only where a topic grows**.

```
Health
 ├─ Health › Diabetes
 │    ├─ Health › Diabetes › Medication
 │    └─ Health › Diabetes › Diet
 ├─ Health › Sleep
 └─ Health › Exercise
```

**Split trigger** (checked after every write, at every level):
- the chain's newest version reaches the per-chain sentence cap *K*, **or**
- its facts form clearly separate groups (sentence embeddings cluster apart).

**Split procedure:**
1. The LLM proposes 2–3 subtopic names for the chain (new prompt `P_split`).
2. Each child chain starts with v1, written from the parent's latest version: only the sentences about that
   subtopic.
3. The parent chain is marked *split*. It keeps all its versions but receives no new ones. Parent ↔ child links
   are stored.
4. New facts are routed to the leaves (P_cat sees leaf paths such as `Health › Sleep`).

**Recursive:** a child that grows splits again by the same rule.

**Guards** (to keep the tree healthy):

| Risk | Guard |
|---|---|
| Too deep | maximum depth (proposed 3 levels) |
| Splitting tiny chains | minimum size: enough distinct fact groups before a split |
| Split ↔ merge oscillation | cooldown of a few sessions after a split or merge; merge threshold set lower than the split trigger (hysteresis) |
| Near-duplicate subtopics | γ similarity check on the proposed names, as for categories today |

**Merge** (inverse): two small, very similar sibling chains can be merged into one, with the same cooldown.

**Reading with a tree** (the reflective loop is unchanged; only candidates change):
- `P_sel` sees a flat list of leaf paths with short descriptions while the tree is small (about 30 leaves or
  fewer); for larger trees it selects level by level.
- Starting context (D2) is built per selected leaf chain.
- Expansion can additionally move to the **parent's pre-split versions** (history from before the split) and to
  **sibling chains** (via the existing shared-link jump).

**Storage changes (planned):** categories get `parent`, `path`, `status` (active / split / merged), and
`created_at_session`. Nodes are unchanged, so the append-only guarantee is kept.

**Why:** prevents one category from turning into a mini-Rsum (capacity limit L3 inside a chain), keeps versions
focused (a sleep update no longer creates a new "Health" version), and gives the anchor sharper targets.

---

## 3. Ablations added for Phase 7

| Variant | Read start | Loop | Categories | Purpose |
|---|---|---|---|---|
| V9 (full, updated) | top-k ∪ newest | reflective | hierarchical (after 4d) | main system |
| V9-SPEC (`chainrsum:V9-spec`) | top-1 similarity only (spec original) | reflective | flat | shows the outdated-anchor problem (question A) |
| V9-flat | top-k ∪ newest | reflective | flat | isolates the benefit of the hierarchy (after 4d) |
| V6 (updated) | top-k ∪ newest | none: start context only | as V9 | measures what the whole reflective loop adds |
| V11 (updated) | top-k ∪ newest | expansion without P_suf, fixed budget of 4 nodes | as V9 | measures what the sufficiency check adds |
| k sweep | k ∈ {1, 2, 3} | reflective | as V9 | token / accuracy trade-off |

Metrics as in plan §5 (quality, retrieval analysis, tokens, LLM calls, latency), plus the memory audit for D3.
Results will be reported whichever way they come out, including if a simpler variant matches the full system.

---

## 4. Implementation plan and status

| Item | Phase | Status |
|---|---|---|
| D1 reflective loop retained | — | decided (no code change) |
| D2 top-k ∪ newest starting context | after Review 1, on `develop` | **implemented** (k = 2) |
| D3 grounded `P_m` line | after Review 1, on `develop` | **implemented** |
| D4 dynamic hierarchical categories | new **Phase 4d**, after Review 1 (≈1 week) | approved as a planned extension |
| New ablation variants | with D2 (V9-SPEC, V6/V11 update), with D4 (V9-flat) | V9-SPEC, V6, V11 done; V9-flat with 4d |

Review 1 was frozen before D2/D3 (`review-1`), so its demo presents question A as a finding with this fix. D4 is
presented as the next step, motivated by the CareCall `Health` example.
