"""Multi-Session Chat (Xu et al., 2022), ParlAI release msc_v0.1.

Download: http://parl.ai/downloads/msc/msc_v0.1.tar.gz -> data/raw/msc/ (extracted).
File: msc/msc_dialogue/session_{N}/{split}.txt, one JSON object per line with
`previous_dialogs` (sessions 1..N-1) and `dialog` (session N).

Role mapping (our protocol choice; the paper does not state it): Speaker 1 = user,
Speaker 2 = assistant, and we generate Speaker 2's turns. Previous sessions have no
speaker ids; they alternate starting with Speaker 1 (ParlAI convention).
"""
from __future__ import annotations

import json
from pathlib import Path

from app.dialogue import ASSISTANT, USER, Session, Turn

from .base import DialogueSample, raw_dir


def _alternating(texts: list[str]) -> list[Turn]:
    return [Turn(USER if i % 2 == 0 else ASSISTANT, t) for i, t in enumerate(texts)]


def parse_line(obj: dict, idx: int) -> DialogueSample:
    past = [
        Session(_alternating([u["text"] for u in d["dialog"]]), session_id=i + 1,
                meta={"time_num": d.get("time_num"), "time_unit": d.get("time_unit")})
        for i, d in enumerate(obj["previous_dialogs"])
    ]
    cur_turns = [Turn(USER if u.get("id") == "Speaker 1" else ASSISTANT, u["text"])
                 for u in obj["dialog"]]
    meta = obj.get("metadata") or {}
    sid = (meta.get("session_id") or len(past)) + 1
    return DialogueSample(
        id=f"msc-{meta.get('initial_data_id', idx)}",
        past_sessions=past,
        current=Session(cur_turns, session_id=sid),
        meta={"personas": obj.get("personas"), "init_personas": obj.get("init_personas")},
    )


def load_msc(session: int = 5, split: str = "test", n: int | None = None,
             root: Path | None = None) -> list[DialogueSample]:
    root = root or raw_dir("msc") / "msc" / "msc_dialogue"
    path = root / f"session_{session}" / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see eval/datasets/msc.py for the download URL")
    out = []
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if line.strip():
                out.append(parse_line(json.loads(line), idx))
            if n and len(out) >= n:
                break
    return out
