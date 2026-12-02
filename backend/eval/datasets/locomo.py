"""LoCoMo (Maharana et al., ACL 2024): very long conversations with memory questions.

Download: https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
-> data/raw/locomo/locomo10.json. 10 conversations, 19-32 sessions, ~1,986 questions.

Mapping choices (ours):
- speaker_a -> user, speaker_b -> assistant; each turn keeps the speaker's name
  ("Caroline: ...") because questions refer to people by name.
- the session date/time is prefixed to the session's first turn (temporal questions).
- shared photos are kept as text: "[shares a photo: <caption>]".
- categories follow LoCoMo's evaluation code: 1 multi-hop, 2 temporal, 3 open-domain,
  4 single-hop, 5 adversarial. Adversarial questions ask about something never said;
  the gold behaviour is "not mentioned" (their `adversarial_answer` is a distractor).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from app.dialogue import ASSISTANT, USER, Session, Turn

from .base import NOT_MENTIONED, QAItem, QASample, raw_dir

FILE = "locomo10.json"
CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
_SESSION_RE = re.compile(r"^session_(\d+)$")
_EVID_RE = re.compile(r"D(\d+):")


def _sessions(conv: dict) -> list[Session]:
    a, b = conv["speaker_a"], conv["speaker_b"]
    nums = sorted(int(m.group(1)) for k in conv if (m := _SESSION_RE.match(k)))
    out = []
    for n in nums:
        turns = []
        for i, t in enumerate(conv[f"session_{n}"]):
            text = f"{t['speaker']}: {t['text'].strip()}"
            if t.get("blip_caption"):
                text += f" [shares a photo: {t['blip_caption']}]"
            if i == 0 and conv.get(f"session_{n}_date_time"):
                text = f"[{conv[f'session_{n}_date_time']}] {text}"
            turns.append(Turn(USER if t["speaker"] == a else ASSISTANT, text))
        out.append(Session(turns, session_id=n, meta={"date": conv.get(f"session_{n}_date_time"),
                                                     "speakers": [a, b]}))
    return out


def parse_conversation(obj: dict, include_adversarial: bool = True) -> QASample:
    items = []
    for i, q in enumerate(obj["qa"]):
        cat = CATEGORIES.get(q["category"], str(q["category"]))
        adversarial = q["category"] == 5
        if adversarial and not include_adversarial:
            continue
        evidence = [e for e in q.get("evidence") or [] if isinstance(e, str)]
        sessions = sorted({int(m.group(1)) for e in evidence for m in [_EVID_RE.match(e)] if m})
        items.append(QAItem(
            id=f"{obj['sample_id']}-q{i}", question=q["question"],
            answer=NOT_MENTIONED if adversarial else str(q.get("answer", "")),
            category=cat, evidence_sessions=sessions, evidence=evidence, unanswerable=adversarial))
    conv = obj["conversation"]
    return QASample(id=obj["sample_id"], sessions=_sessions(conv), questions=items,
                    meta={"speakers": [conv["speaker_a"], conv["speaker_b"]]})


def load_locomo(n: int | None = None, path: Path | None = None, include_adversarial: bool = True,
                max_questions: int | None = None, categories: list[str] | None = None) -> list[QASample]:
    path = path or raw_dir("locomo") / FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see eval/datasets/locomo.py for the URL")
    out = []
    for obj in json.loads(path.read_text(encoding="utf-8"))[: n or None]:
        s = parse_conversation(obj, include_adversarial)
        if categories:
            s.questions = [q for q in s.questions if q.category in categories]
        if max_questions:
            s.questions = s.questions[:max_questions]
        out.append(s)
    return out
