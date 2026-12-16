"""Calibrate the category-merge threshold γ for the configured embedding model.

Embeds labelled pairs of category texts ("name: example facts") that SHOULD merge
(same topic, different label) and that should NOT merge (different topics), then
reports the score distributions and the γ that best separates them.

    python -m scripts.calibrate_gamma            # uses EMBED_PROVIDER / EMBED_MODEL

Only embedding calls are made (no chat model), so it does not use Groq quota.
"""
from __future__ import annotations

import sys

import numpy as np

from app.llm.base import cosine
from app.llm.factory import make_embedder
from app.memory.embedder import category_text

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# (label A, facts A, label B, facts B)
SAME = [
    ("Health", "has diabetes; takes medicine every morning", "Medical", "sees a doctor for blood sugar"),
    ("Health", "wants to lose weight", "Fitness", "started running three times a week"),
    ("Diet", "became vegetarian", "Food preferences", "does not eat meat; loves pasta"),
    ("Work", "analyst at a bank", "Career", "promoted to manager"),
    ("Job", "works long hours as a nurse", "Work", "night shifts at the hospital"),
    ("Family", "has two kids", "Children", "daughter started school"),
    ("Hobbies", "plays guitar", "Interests", "enjoys painting on weekends"),
    ("Pets", "has a dog named Max", "Animals", "adopted a cat last year"),
    ("Travel", "visited Japan last spring", "Vacations", "planning a trip to Italy"),
    ("Relationships", "married to a lawyer", "Partner", "husband works long hours"),
    ("Sleep", "can't sleep well at night", "Health", "feet are numb so sleeps badly"),
    ("Exercise", "goes to the gym five times a week", "Fitness", "lifts weights"),
]
DIFF = [
    ("Health", "has diabetes; takes medicine", "Work", "analyst at a bank"),
    ("Diet", "became vegetarian", "Career", "promoted to manager"),
    ("Pets", "has a dog named Max", "Work", "works as a teacher"),
    ("Hobbies", "plays guitar", "Health", "has high blood pressure"),
    ("Family", "has two kids", "Travel", "visited Japan last spring"),
    ("Car", "owns a Jeep", "Diet", "does not eat meat"),
    ("Music", "likes jazz", "Finances", "saving money for a house"),
    ("Education", "studying computer science", "Pets", "adopted a cat"),
    ("Location", "lives in New England", "Hobbies", "enjoys painting"),
    ("Weather", "dislikes cold winters", "Work", "night shifts at the hospital"),
    ("Exercise", "goes to the gym", "Family", "married with two kids"),
    ("Food", "loves pasta", "Travel", "planning a trip to Italy"),  # deliberately close-ish
]


def main() -> int:
    emb = make_embedder()
    texts = []
    for a, fa, b, fb in SAME + DIFF:
        texts += [category_text(a, fa), category_text(b, fb)]
    v = emb.embed(texts)
    scores = [cosine(v[i], v[i + 1]) for i in range(0, len(texts), 2)]
    same, diff = np.array(scores[:len(SAME)]), np.array(scores[len(SAME):])

    print(f"embedding model: {emb.provider}/{emb.model}\n")
    for (a, _, b, _), s in zip(SAME, same):
        print(f"  SAME  {s:.3f}  {a} ~ {b}")
    for (a, _, b, _), s in zip(DIFF, diff):
        print(f"  DIFF  {s:.3f}  {a} ~ {b}")
    print(f"\nSAME: min {same.min():.3f} mean {same.mean():.3f} | DIFF: max {diff.max():.3f} mean {diff.mean():.3f}")

    best = max(np.arange(0.30, 0.95, 0.005),
               key=lambda g: (np.sum(same >= g) + np.sum(diff < g), -abs(g - (same.min() + diff.max()) / 2)))
    acc = (np.sum(same >= best) + np.sum(diff < best)) / (len(same) + len(diff))
    print(f"best γ ≈ {best:.3f} (pair accuracy {acc:.0%}); spec default 0.5 accuracy "
          f"{(np.sum(same >= 0.5) + np.sum(diff < 0.5)) / (len(same) + len(diff)):.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
