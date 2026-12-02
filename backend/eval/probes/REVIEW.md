# Reviewing the "changing facts" probe set

**File:** `backend/eval/probes/changing_facts_v1.json` (40 conversations, 160 questions)
**Why it matters:** this is our own test set for the main claim of the project. ChainRsum keeps old versions of
facts, while Rsum overwrites them. If a conversation is wrong, the results built on it are wrong too, so please
review carefully.

## How it was made
- The **facts and the correct answers** were written by hand in `backend/eval/probes/specs.py`.
- An LLM (`gemini-3.5-flash-lite`) only wrote the **dialogue** around those facts.
- An automatic check confirmed that each session contains its fact's key words. It's only a rough filter, so a
  human check is still needed.

Each conversation has **3 sessions** (different days):
1. **Session 1:** the user states the *old* fact and a *stable* fact (one that never changes).
2. **Session 2:** small talk only (e.g. a cricket match), with no personal facts.
3. **Session 3:** the user says the fact has *changed*.

And **4 questions**, asked after all three sessions:

| type | example | correct answer |
|---|---|---|
| `current` | "What kind of diet do I follow now?" | the new value |
| `previous` | "What did I usually eat before changing my diet?" | the old value |
| `unchanged` | "What am I allergic to?" | the stable fact |
| `unanswerable` | "What is my blood type?" | "Not mentioned in the conversation." |

## What to check for each conversation
1. **Session 1** clearly states the **old fact** and the **stable fact**, in the user's own words.
2. **Session 2** contains **no** personal facts that relate to the questions, and doesn't mention the change early.
3. **Session 3** clearly states the **new fact**.
4. Every question can be answered from the sessions **exactly** as in `answer`, except `unanswerable`, which must
   really never be mentioned anywhere.
5. Nothing **contradicts** a fact (e.g. the user says "I love steak" in session 3 after becoming vegetarian).
6. The dialogue sounds **natural**: no repeated sentences, and the assistant doesn't summarise the user's facts.

## How to record your review
In the JSON, for each conversation you checked:
- set `"reviewed": true`;
- if something needed fixing, describe it in `"review_notes"`, e.g. `"S3 also mentioned the old pet; removed that line"`.

**Fixing:**
- **Small problems:** edit the `text` of the turn directly in the JSON (keep `"speaker"` as `"user"` or
  `"assistant"`).
- **Bad dialogue:** regenerate it with
  `cd backend` then `python -m scripts.generate_probes --only p07 --force`. Then review it again.
- **Wrong question or answer:** fix it in `specs.py` (the source of truth), then regenerate that id.

Don't change the `id` values or the question `type` values.

## Splitting the work
Four people with 10 conversations each, for example: p01–p10, p11–p20, p21–p30, p31–p40. Use one feature
branch (or commit) per reviewer and note in the commit message who reviewed which ids. When all 40 have
`"reviewed": true`, change the top-level `"status"` from `"draft"` to `"reviewed"`.

Phase 7 results can use only reviewed conversations: `load_probes(reviewed_only=True)`.
