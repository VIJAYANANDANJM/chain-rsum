"""Changing-facts probe benchmark (`eval/probes/changing_facts_v1.json`).

Gold answers live in hand-written specs (`eval/probes/specs.py`); conversations are
reviewed multi-session dialogues testing four categories:
  - current:      updated fact from session 3 (gold = new value)
  - previous:     superseded fact from session 1 (tests whether history survives updates)
  - unchanged:    stable fact from session 1 alongside distraction in session 2
  - unanswerable: never mentioned anywhere (gold = NOT_MENTIONED abstention)

Native `evidence_sessions` on answerable questions automatically populate session-level
retrieval annotations via `build_probes_annotations()`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from app.dialogue import ASSISTANT, USER, Session, Turn

from ..annotations import AnnotationBundle, RetrievalAnnotation
from .base import NOT_MENTIONED, DialogueSample, Target

FILE = Path(__file__).resolve().parents[1] / "probes" / "changing_facts_v1.json"


def load_probes(
    session: int = 0,
    n: int | None = None,
    path: Path | None = None,
    reviewed_only: bool = False,
    categories: Sequence[str] | None = None,
) -> list[DialogueSample]:
    """Load changing-facts probe conversations as DialogueSample objects."""
    path = path or FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run python -m scripts.generate_probes")
    data = json.loads(path.read_text(encoding="utf-8"))
    wanted_cats = {c.strip().lower() for c in categories if c.strip()} if categories else None

    out: list[DialogueSample] = []
    for c in data.get("conversations", []):
        if reviewed_only and not c.get("reviewed"):
            continue
        past = [
            Session(
                [Turn(USER if t["speaker"] == "user" else ASSISTANT, t["text"]) for t in s["turns"]],
                session_id=int(s["session_id"]),
            )
            for s in c.get("sessions", [])
        ]
        # Default CLI passes --session 5; only cap sessions if explicitly smaller than max probe session.
        if session and 0 < session < max((s.session_id for s in past), default=0):
            past = [s for s in past if s.session_id <= session]
        max_sid = max((s.session_id for s in past), default=0)

        qa_targets: list[Target] = []
        qa_meta: dict[int, dict] = {}
        for qi, q in enumerate(c.get("questions", [])):
            qtype = str(q.get("type", "")).strip()
            if wanted_cats is not None and qtype.lower() not in wanted_cats:
                continue
            ev_sids = [
                f"session:{int(sid)}"
                for sid in (q.get("evidence_sessions") or [])
                if max_sid == 0 or int(sid) <= max_sid
            ]
            unanswerable = qtype == "unanswerable"
            ref = NOT_MENTIONED if unanswerable else str(q.get("answer", "")).strip()
            qa_targets.append(Target(turn_idx=qi, context=[Turn(USER, str(q["question"]).strip())], reference=ref))
            qa_meta[qi] = {
                "id": q.get("id", f"{c['id']}-q{qi}"),
                "category": qtype,
                "category_name": qtype,
                "unanswerable": unanswerable,
                "evidence_sessions": ev_sids,
            }

        out.append(DialogueSample(
            id=str(c["id"]),
            past_sessions=past,
            current=Session([], session_id=max_sid + 1),
            meta={
                "topic": c.get("topic", ""),
                "reviewed": bool(c.get("reviewed", False)),
                "facts": dict(c.get("facts") or {}),
                "qa_meta": qa_meta,
            },
            qa_targets=qa_targets,
        ))
        if n and len(out) >= n:
            break
    return out


def build_probes_annotations(samples: list[DialogueSample]) -> AnnotationBundle:
    """Build native session-level retrieval annotations from probe `evidence_sessions`."""
    ret: list[RetrievalAnnotation] = []
    for sample in samples:
        qa_meta = sample.meta.get("qa_meta") or {}
        for t in sample.targets():
            ev_sids = (qa_meta.get(t.turn_idx) or {}).get("evidence_sessions") or []
            if not ev_sids:
                continue
            ret.append(RetrievalAnnotation(
                dialog_id=sample.id,
                turn_idx=t.turn_idx,
                granularity="session",
                relevant=ev_sids,
                annotator="probes-native-evidence",
            ))
    return AnnotationBundle(dataset="probes", retrieval=ret)

