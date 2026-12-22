# Ground-Truth Annotation Schema (`eval.annotations`)

MSC and CareCall do **not** natively include gold retrieval rankings, verified atomic-fact verdicts,
claim-level hallucination labels, or typed knowledge-update labels. Rather than fabricating pseudo-labels,
`eval/runner.py` reports those metrics as **`N/A`** unless a researcher supplies a validated annotation JSON file
via `--annotations <path>`.

## Dataset Annotation Audit

| Metric | MSC | CareCall | Ground Truth Required |
|---|---|---|---|
| Token F1, BLEU-1, BLEU-2 | Yes | Yes | Gold Session-N assistant reply (native) |
| AMT, ALC, APT, word counts | Yes | Yes | Logged automatically during run (native) |
| Recall@K, MRR, NDCG@K | Manual | Manual | Per-turn relevant `node_id`s or `session:{id}`s (binary or graded) |
| Factual Precision / Recall / F1 | Manual | Manual* | Per-(engine, dialog) verified stored facts + gold relevant facts |
| Hallucination Rate | Manual | Manual | Per-(engine, dialog, turn) atomic claims labeled for memory & conversation support |
| Knowledge Update Accuracy | Manual | Manual* | Per-(engine, dialog) typed update verdicts checked against final stored memory |

*\*CareCall includes auto-translated per-session `memory[]` and `summary[]` strings in `Session.meta`, which are helpful reference material for human annotators—they are not auto-converted into unverified ground-truth verdicts.*

## Granularity Notes

- **`retrieval.granularity = "node"`**: evaluates `ChainRsum` and all its variants using ranked `node_id`s (`"Work#1"`, etc.). `Rsum` (opaque global summary) and `ContextOnly` (verbatim sessions) report `N/A` because they do not retrieve at node granularity.
- **`retrieval.granularity = "session"`**: evaluates `ChainRsum` (and variants) and `ContextOnly` using ranked `session:{id}` IDs. `Rsum` reports `N/A` because it injects one global summary with no retrieval step.

## Blank JSON Template

```json
{
  "schema_version": "1.0",
  "dataset": "msc",
  "retrieval": [
    {
      "dialog_id": "msc-123",
      "turn_idx": 1,
      "granularity": "node",
      "relevant": {
        "Work#1": 2.0,
        "Work#2": 1.0
      },
      "annotator": "annotator-1",
      "notes": "Binary lists like [\"Work#1\", \"Work#2\"] are also accepted."
    }
  ],
  "factual": [
    {
      "engine": "chainrsum",
      "dialog_id": "msc-123",
      "stored_facts": [
        {
          "fact": "User works as a bank analyst",
          "correct": true,
          "gold_id": "g1",
          "source": "session 1 turn 2"
        }
      ],
      "gold_facts": [
        {
          "id": "g1",
          "text": "User works as a bank analyst"
        }
      ],
      "annotator": "annotator-1"
    }
  ],
  "hallucination": [
    {
      "engine": "chainrsum",
      "dialog_id": "msc-123",
      "turn_idx": 1,
      "claims": [
        {
          "claim": "You previously worked at NorthBank.",
          "supported_by_memory": false,
          "supported_by_conversation": true,
          "evidence_ref": "current session turn 0",
          "notes": "NOT counted as hallucinated because original conversation supports it."
        }
      ],
      "annotator": "annotator-1"
    }
  ],
  "knowledge_updates": [
    {
      "engine": "chainrsum",
      "dialog_id": "msc-123",
      "updates": [
        {
          "fact_id": "diet",
          "category": "Health",
          "update_type": "updated",
          "expected_latest": "vegetarian (previously ate meat)",
          "previous_value": "ate meat daily",
          "correct": true,
          "notes": "Allowed update_type: new | updated | contradictory | superseded | unchanged"
        }
      ],
      "annotator": "annotator-1"
    }
  ]
}
```

## Integrity Rules

- Never mix annotations from different datasets in one run (`load_annotations(..., expected_dataset=...)` enforces this).
- Never use LLM-generated labels unverified as ground truth. If using an LLM judge later, label those runs clearly as judge-estimated rather than human ground truth.

