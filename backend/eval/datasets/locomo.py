"""LoCoMo long-horizon conversational memory benchmark (Maharana et al., 2024).

Download:
  https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
  -> data/raw/locomo/locomo10.json

Structure: 10 multi-session dialogues (19-32 sessions each, ~11k-22k tokens each)
with 1,986 human-authored QA pairs across categories:
  1 = multi-hop, 2 = temporal, 3 = open-domain, 4 = single-hop, 5 = adversarial
  (category 5 has `adversarial_answer` and no gold `answer`, so it is excluded from
   answer-overlap QA scoring unless evaluated with a separate abstention protocol).

Native evidence annotations: each QA pair provides `evidence` dialogue turn IDs
like `"D1:3"` (session 1, turn 3), which map cleanly to `"session:1"` for
ground-truth session-level retrieval metrics (Recall@K, MRR, NDCG@K) with zero
fabricated labels.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

from app.dialogue import ASSISTANT, USER, Session, Turn

from ..annotations import AnnotationBundle, RetrievalAnnotation
from .base import NOT_MENTIONED, DialogueSample, Target, raw_dir

FILE = "locomo10.json"
_SESSION_RE = re.compile(r"^session_(\d+)$")
_DIA_RE = re.compile(r"^D(\d+):")
CATEGORY_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}


def evidence_sessions(evidence: list[str] | None) -> list[str]:
    """Map LoCoMo turn IDs like 'D3:12' -> deduplicated ['session:3', ...]."""
    out: list[str] = []
    seen: set[str] = set()
    for ev in evidence or []:
        m = _DIA_RE.match(str(ev).strip())
        if not m:
            continue
        sid = f"session:{int(m.group(1))}"
        if sid not in seen:
            seen.add(sid)
            out.append(sid)
    return out


def parse_sample(
    obj: dict,
    session: int = 0,
    *,
    categories: Sequence[str] | None = None,
    include_adversarial: bool = False,
) -> DialogueSample:
    """Parse one LoCoMo conversation object.

    `session`: if > 0, keep only sessions 1..`session` and filter QA pairs to those
               whose evidence dialogue IDs all lie within 1..`session`. If <= 0,
               keep all sessions and answerable QA pairs (categories 1-4; category 5
               when `include_adversarial=True`).
    """
    conv = obj["conversation"]
    speaker_a = conv.get("speaker_a", "Speaker A")
    speaker_b = conv.get("speaker_b", "Speaker B")
    sess_nums = sorted(
        int(m.group(1))
        for k in conv
        if (m := _SESSION_RE.match(k))
    )
    if session and session > 0:
        sess_nums = [n for n in sess_nums if n <= session]
    max_sess = max(sess_nums) if sess_nums else 0

    past: list[Session] = []
    for n in sess_nums:
        dt = conv.get(f"session_{n}_date_time") or ""
        turns: list[Turn] = []
        for idx, t in enumerate(conv.get(f"session_{n}", [])):
            sp_name = t.get("speaker", "")
            role = USER if sp_name == speaker_a else ASSISTANT
            text = (t.get("text") or "").strip()
            cap = (t.get("blip_caption") or "").strip()
            if cap:
                text = f"{text} [image: {cap}]".strip()
            if not text:
                continue
            prefix = f"[{dt}] " if (idx == 0 and dt) else ""
            turns.append(Turn(role, f"{prefix}{sp_name}: {text}"))
        if turns:
            past.append(Session(turns, session_id=n, meta={"date_time": dt}))

    wanted_cats = {c.strip().lower() for c in categories if c.strip()} if categories else None
    qa_targets: list[Target] = []
    qa_meta: dict[int, dict] = {}
    for qi, q in enumerate(obj.get("qa", [])):
        cat = q.get("category")
        cat_name = CATEGORY_NAMES.get(cat, str(cat))
        is_adv = cat == 5
        if is_adv and not include_adversarial:
            continue
        if not is_adv and ("answer" not in q or q["answer"] is None):
            continue
        if wanted_cats is not None and cat_name.lower() not in wanted_cats and str(cat).lower() not in wanted_cats:
            continue
        ev_sids = evidence_sessions(q.get("evidence"))
        if session and session > 0 and not is_adv:
            ev_nums = [int(s.split(":")[1]) for s in ev_sids]
            if not ev_nums or max(ev_nums) > max_sess:
                continue
        question = str(q["question"]).strip()
        answer = NOT_MENTIONED if is_adv else str(q["answer"]).strip()
        qa_targets.append(Target(turn_idx=qi, context=[Turn(USER, question)], reference=answer))
        qa_meta[qi] = {
            "category": cat,
            "category_name": cat_name,
            "unanswerable": is_adv,
            "evidence": list(q.get("evidence") or []),
            "evidence_sessions": [] if is_adv else ev_sids,
        }

    return DialogueSample(
        id=str(obj.get("sample_id", "locomo-0")),
        past_sessions=past,
        current=Session([], session_id=max_sess + 1),
        meta={
            "speaker_a": speaker_a,
            "speaker_b": speaker_b,
            "total_sessions": len(past),
            "qa_meta": qa_meta,
        },
        qa_targets=qa_targets,
    )


def load_locomo(
    session: int = 0,
    n: int | None = None,
    path: Path | None = None,
    sample_ids: list[str] | None = None,
    categories: Sequence[str] | None = None,
    include_adversarial: bool = False,
) -> list[DialogueSample]:
    """Load LoCoMo conversations. Pass `session=0` for all sessions (default)."""
    path = path or raw_dir("locomo") / FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see eval/datasets/locomo.py for the URL")
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[DialogueSample] = []
    wanted = set(sample_ids) if sample_ids else None
    for obj in data:
        sid = str(obj.get("sample_id", ""))
        if wanted is not None and sid not in wanted:
            continue
        out.append(parse_sample(
            obj, session=session, categories=categories, include_adversarial=include_adversarial,
        ))
        if n and len(out) >= n:
            break
    return out


def build_locomo_annotations(samples: list[DialogueSample]) -> AnnotationBundle:
    """Build native session-level retrieval annotations from LoCoMo `evidence` IDs."""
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
                annotator="locomo-native-evidence",
            ))
    return AnnotationBundle(dataset="locomo", retrieval=ret)

