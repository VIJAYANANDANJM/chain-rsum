"""Calibrate the category-merge threshold γ for the configured embedding model.

Embeds labelled pairs of category texts ("name: example facts") that SHOULD merge
(same topic, different label) and that should NOT merge (different topics), then
reports the score distributions and the γ that best separates them.

    python -m scripts.calibrate_gamma                      # full 76-pair set
    python -m scripts.calibrate_gamma --quick              # original 24 pairs
    python -m scripts.calibrate_gamma --save-json out.json # save raw scores & stats

Only embedding calls are made (no chat model), so it does not use Groq quota.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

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

EXTENDED_SAME = [
    ("Housing", "rents a studio near downtown", "Home", "bought a townhouse with a yard"),
    ("Location", "moved from Boston to Austin", "City", "relocated to Seattle"),
    ("Finances", "saving for a house deposit", "Budget", "tracks monthly expenses carefully"),
    ("Money", "paying off student loans", "Finances", "invests in index funds"),
    ("Education", "studying computer science", "School", "finishing a master's thesis"),
    ("Cooking", "loves making homemade ramen", "Food", "prefers spicy Thai dishes"),
    ("Diet", "switched from vegan to pescatarian", "Nutrition", "avoids gluten and dairy"),
    ("Pets", "adopted a rescue golden retriever", "Dog", "walks Milo 5 km every morning"),
    ("Medical", "mild asthma triggered by cold air", "Health", "uses an inhaler before jogging"),
    ("Allergies", "seasonal pollen allergy", "Health", "takes antihistamines in spring"),
    ("Career", "became product manager at CloudGrid", "Employment", "joined HarborAI as VP"),
    ("Work", "freelance consultant from home", "Job", "started a remote software gig"),
    ("Family", "parents live in Chicago", "Relatives", "visiting sister for Thanksgiving"),
    ("Partner", "engaged to Maya", "Relationships", "anniversary dinner in June"),
    ("Friends", "hosts board game nights", "Social", "meets college roommates weekly"),
    ("Music", "learning jazz piano", "Hobbies", "collects vintage vinyl records"),
    ("Sports", "plays badminton on Tuesdays", "Fitness", "trains for a half marathon"),
    ("Travel", "booked flights to Lisbon", "Trips", "backpacked across Peru"),
    ("Commute", "rides the subway to work", "Transportation", "bought an electric bike"),
    ("Vehicles", "drives a blue Honda Civic", "Car", "needs to service the SUV brakes"),
    ("Daily routine", "wakes up at 6 AM for coffee", "Habits", "reads 20 pages before bed"),
    ("Sleep", "takes melatonin for jet lag", "Rest", "averages six hours on weekdays"),
    ("Tech", "switched to Linux laptop", "Devices", "built a custom mechanical keyboard"),
    ("Reading", "likes science fiction novels", "Books", "listening to history audiobooks"),
    ("Goals", "wants to learn Spanish", "Plans", "preparing for a marathon next year"),
    ("Volunteering", "helps at a local food bank", "Community", "tutors high school math"),
]
EXTENDED_DIFF = [
    ("Housing", "bought a townhouse in Austin", "Music", "learning jazz piano"),
    ("Location", "relocated to Seattle", "Diet", "switched to pescatarian"),
    ("Finances", "saving for a house deposit", "Pets", "adopted a golden retriever"),
    ("Budget", "tracks monthly expenses", "Sleep", "has trouble falling asleep"),
    ("Education", "finishing a master's thesis", "Car", "drives a Honda Civic"),
    ("School", "taking an algorithms course", "Cooking", "makes sourdough bread"),
    ("Diet", "became vegetarian last month", "Travel", "booked flights to Lisbon"),
    ("Cooking", "loves spicy Thai dishes", "Work", "engineering lead at CloudGrid"),
    ("Allergies", "takes antihistamines in spring", "Reading", "likes science fiction novels"),
    ("Medical", "sees a physiotherapist weekly", "Tech", "built a mechanical keyboard"),
    ("Career", "VP of Product at HarborAI", "Sports", "plays badminton on Tuesdays"),
    ("Job", "freelance consultant from home", "Family", "sister moved to Denver"),
    ("Partner", "engaged to Maya", "Vehicles", "SUV needs new tires"),
    ("Friends", "hosts board game nights", "Finances", "paying off student loans"),
    ("Pets", "has a cat named Pepper", "Weather", "prefers sunny dry climates"),
    ("Dog", "walks Milo every morning", "Education", "enrolled in a night class"),
    ("Travel", "planning a two-week Japan trip", "Medical", "blood pressure is elevated"),
    ("Vacations", "went snorkeling in Bali", "Budget", "refinanced a mortgage"),
    ("Commute", "takes the metro downtown", "Food", "dislikes cilantro"),
    ("Car", "bought a hybrid sedan", "Relationships", "celebrating fifth anniversary"),
    ("Habits", "writes in a morning journal", "Housing", "lease renews in October"),
    ("Sleep", "uses a white noise machine", "Volunteering", "helps at a food bank"),
    ("Tech", "switched to a Linux laptop", "Health", "recovering from a knee sprain"),
    ("Reading", "reads biography books", "Location", "lives near Green Lake"),
    ("Sports", "swims twice a week", "Money", "opened a retirement account"),
    ("Food", "prefers iced coffee", "Pets", "golden retriever hates thunder"),
]


def evaluate_pairs(same_pairs, diff_pairs, embedder, default_gamma: float = 0.64) -> dict:
    texts = []
    for a, fa, b, fb in same_pairs + diff_pairs:
        texts += [category_text(a, fa), category_text(b, fb)]
    v = embedder.embed(texts)
    scores = [cosine(v[i], v[i + 1]) for i in range(0, len(texts), 2)]
    same, diff = np.array(scores[:len(same_pairs)]), np.array(scores[len(same_pairs):])
    total = len(same) + len(diff)
    best = float(max(
        np.arange(0.30, 0.95, 0.005),
        key=lambda g: (np.sum(same >= g) + np.sum(diff < g), -abs(g - (same.min() + diff.max()) / 2)),
    ))

    def _acc(g: float) -> float:
        return float((np.sum(same >= g) + np.sum(diff < g)) / total)

    return {
        "provider": embedder.provider,
        "model": embedder.model,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_same": len(same_pairs),
        "n_diff": len(diff_pairs),
        "same_stats": {"min": round(float(same.min()), 4), "mean": round(float(same.mean()), 4),
                       "max": round(float(same.max()), 4)},
        "diff_stats": {"min": round(float(diff.min()), 4), "mean": round(float(diff.mean()), 4),
                       "max": round(float(diff.max()), 4)},
        "best_gamma": round(best, 3),
        "best_accuracy": round(_acc(best), 4),
        "default_gamma": default_gamma,
        "default_gamma_accuracy": round(_acc(default_gamma), 4),
        "spec_0_5_accuracy": round(_acc(0.5), 4),
        "pairs": [
            {"kind": "same", "a": a, "b": b, "score": round(float(s), 4)}
            for (a, _, b, _), s in zip(same_pairs, same)
        ] + [
            {"kind": "diff", "a": a, "b": b, "score": round(float(s), 4)}
            for (a, _, b, _), s in zip(diff_pairs, diff)
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="use only the original 24 pairs")
    ap.add_argument("--save-json", type=Path, help="save full calibration results as JSON")
    args = ap.parse_args()

    same_pairs = list(SAME) if args.quick else list(SAME) + list(EXTENDED_SAME)
    diff_pairs = list(DIFF) if args.quick else list(DIFF) + list(EXTENDED_DIFF)
    emb = make_embedder()
    report = evaluate_pairs(same_pairs, diff_pairs, emb)

    print(f"embedding model: {report['provider']}/{report['model']} "
          f"({report['n_same']} same + {report['n_diff']} diff pairs)\n")
    for p in report["pairs"]:
        print(f"  {p['kind'].upper():4s}  {p['score']:.3f}  {p['a']} ~ {p['b']}")
    ss, ds = report["same_stats"], report["diff_stats"]
    print(f"\nSAME: min {ss['min']:.3f} mean {ss['mean']:.3f} max {ss['max']:.3f} | "
          f"DIFF: min {ds['min']:.3f} mean {ds['mean']:.3f} max {ds['max']:.3f}")
    print(f"best γ ≈ {report['best_gamma']:.3f} (pair accuracy {report['best_accuracy']:.0%}); "
          f"default {report['default_gamma']} accuracy {report['default_gamma_accuracy']:.0%}; "
          f"spec default 0.5 accuracy {report['spec_0_5_accuracy']:.0%}")
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"saved calibration report to {args.save_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
