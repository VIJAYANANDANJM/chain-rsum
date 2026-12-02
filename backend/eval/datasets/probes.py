"""Our "changing facts" probe set (eval/probes/changing_facts_v1.json).

Gold answers come from hand-written specs (eval/probes/specs.py); dialogue was written by
an LLM and is reviewed by the team (eval/probes/REVIEW.md). Question types: current,
previous, unchanged, unanswerable.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.dialogue import ASSISTANT, USER, Session, Turn

from .base import NOT_MENTIONED, QAItem, QASample

FILE = Path(__file__).resolve().parents[1] / "probes" / "changing_facts_v1.json"


def load_probes(n: int | None = None, path: Path | None = None,
                reviewed_only: bool = False) -> list[QASample]:
    path = path or FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run python -m scripts.generate_probes")
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for c in data["conversations"]:
        if reviewed_only and not c.get("reviewed"):
            continue
        sessions = [Session([Turn(USER if t["speaker"] == "user" else ASSISTANT, t["text"])
                             for t in s["turns"]], session_id=s["session_id"]) for s in c["sessions"]]
        qs = [QAItem(id=q["id"], question=q["question"],
                     answer=NOT_MENTIONED if q["type"] == "unanswerable" else q["answer"],
                     category=q["type"], evidence_sessions=q.get("evidence_sessions", []),
                     unanswerable=q["type"] == "unanswerable") for q in c["questions"]]
        out.append(QASample(id=c["id"], sessions=sessions, questions=qs,
                            meta={"topic": c["topic"], "reviewed": c.get("reviewed", False)}))
        if n and len(out) >= n:
            break
    return out
