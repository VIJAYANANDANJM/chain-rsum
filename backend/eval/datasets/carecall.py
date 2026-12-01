"""CareCall memory dataset (Bae et al., 2022), English machine translation.

Download (default branch is `master`):
  https://raw.githubusercontent.com/naver-ai/carecall-memory/master/data/carecall-memory_en_auto_translated.json
  -> data/raw/carecall/
Format: list of dialogues; each is a list of sessions {guid, dialogue[{role,text}],
memory[...], summary[...]}. role "system" = the care-call bot (assistant).
Only dialogues with at least `session` sessions are used (638 have all 5).
"""
from __future__ import annotations

import json
from pathlib import Path

from app.dialogue import ASSISTANT, USER, Session, Turn

from .base import DialogueSample, raw_dir

FILE = "carecall-memory_en_auto_translated.json"


def _session(s: dict, sid: int) -> Session:
    turns = [Turn(ASSISTANT if u["role"] == "system" else USER, u["text"]) for u in s["dialogue"]]
    return Session(turns, session_id=sid,
                   meta={"guid": s["guid"], "gold_memory": s.get("memory", []),
                         "gold_summary": s.get("summary", [])})


def load_carecall(session: int = 5, n: int | None = None,
                  path: Path | None = None) -> list[DialogueSample]:
    path = path or raw_dir("carecall") / FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see eval/datasets/carecall.py for the URL")
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for dlg in data:
        if len(dlg) < session:
            continue
        sessions = [_session(s, i + 1) for i, s in enumerate(dlg[:session])]
        guid = dlg[0]["guid"].rsplit("-S", 1)[0]
        out.append(DialogueSample(id=f"carecall-{guid}", past_sessions=sessions[:-1],
                                  current=sessions[-1],
                                  meta={"gold_summary": sessions[-1].meta["gold_summary"]}))
        if n and len(out) >= n:
            break
    return out
