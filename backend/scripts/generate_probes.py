"""Generate the "changing facts" probe set (dialogue only; gold answers come from
eval/probes/specs.py). Resumable: existing conversations in the output file are kept.

    python -m scripts.generate_probes                  # judge model (JUDGE_PROVIDER/MODEL)
    python -m scripts.generate_probes --only p01,p02 --force

The output is a DRAFT for human review (see eval/probes/REVIEW.md).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

from app.config import get_settings
from app.llm.factory import make_llm
from app.llm.json_utils import chat_json
from app.prompts import render
from eval.datasets.base import NOT_MENTIONED
from eval.probes.specs import SPECS

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

OUT = Path(__file__).resolve().parents[1] / "eval" / "probes" / "changing_facts_v1.json"
STOP = set("a an the i my me is are was were and or to of in on at for with by every now new old "
           "about after before day days week weeks usually mostly last month months year years night "
           "ago today lately these".split())


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2}


def validate(x) -> list[list[dict]]:
    sessions = x["sessions"]
    if not isinstance(sessions, list) or len(sessions) != 3:
        raise ValueError("need exactly 3 sessions")
    out = []
    for s in sessions:
        turns = [{"speaker": "user" if str(t["speaker"]).lower() == "user" else "assistant",
                  "text": str(t["text"]).strip()} for t in s["turns"] if str(t.get("text", "")).strip()]
        if len(turns) < 4 or turns[0]["speaker"] != "user":
            raise ValueError("each session needs >= 4 turns starting with the user")
        out.append(turns)
    return out


def auto_check(spec, sessions) -> list[str]:
    """Cheap sanity check for reviewers: does each session contain its fact's key words?"""
    pid, topic, old, new, *_ = spec
    stable = spec[8]
    text = [" ".join(t["text"] for t in s if t["speaker"] == "user").lower() for s in sessions]
    problems = []
    for label, fact, idx in (("old fact", old, 0), ("stable fact", stable, 0), ("new fact", new, 2)):
        kw = _keywords(fact)
        if kw and not (kw & _keywords(text[idx])):
            problems.append(f"{label} not clearly stated in session {idx + 1}")
    if (_keywords(new) - _keywords(old)) & _keywords(text[1]):
        problems.append("session 2 may mention the new fact early")
    return problems


def build(spec, sessions, problems) -> dict:
    (pid, topic, old, new, cq, ca, pq, pa, stable, sq, sa, uq, filler) = spec
    return {
        "id": pid, "topic": topic, "reviewed": False, "review_notes": "", "auto_check": problems,
        "facts": {"old": old, "new": new, "stable": stable, "filler": filler},
        "sessions": [{"session_id": i + 1, "turns": s} for i, s in enumerate(sessions)],
        "questions": [
            {"id": f"{pid}-current", "type": "current", "question": cq, "answer": ca, "evidence_sessions": [3]},
            {"id": f"{pid}-previous", "type": "previous", "question": pq, "answer": pa, "evidence_sessions": [1]},
            {"id": f"{pid}-unchanged", "type": "unchanged", "question": sq, "answer": sa, "evidence_sessions": [1]},
            {"id": f"{pid}-unanswerable", "type": "unanswerable", "question": uq, "answer": NOT_MENTIONED,
             "evidence_sessions": []},
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--only", help="comma-separated probe ids")
    ap.add_argument("--force", action="store_true", help="regenerate even if present")
    ap.add_argument("--recheck", action="store_true", help="only re-run auto checks (no LLM calls)")
    a = ap.parse_args()
    if a.recheck:
        data = json.loads(OUT.read_text(encoding="utf-8"))
        specs = {sp[0]: sp for sp in SPECS}
        for c in data["conversations"]:
            c["auto_check"] = auto_check(specs[c["id"]], [s["turns"] for s in c["sessions"]])
            print(f"  {c['id']} {'OK' if not c['auto_check'] else 'CHECK: ' + '; '.join(c['auto_check'])}")
        OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0
    s = get_settings()
    llm = make_llm(a.provider or s.judge_provider, a.model or s.judge_model)
    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {
        "name": "changing-facts probe set", "version": 1, "status": "draft",
        "generator": {"provider": llm.provider, "model": llm.model, "date": str(date.today())},
        "conversations": []}
    have = {c["id"]: c for c in data["conversations"]}
    only = set(a.only.split(",")) if a.only else None
    for spec in SPECS:
        pid = spec[0]
        if (only and pid not in only) or (pid in have and not a.force):
            continue
        (_, topic, old, new, *_rest) = spec
        prompt = render("probe_dialogue", old=old, new=new, stable=spec[8], filler=spec[12])
        res = chat_json(llm, [{"role": "user", "content": prompt}], validate=validate, fallback=None,
                        schema_hint='{"sessions": [{"turns": [{"speaker": "user", "text": "..."}]}]}',
                        purpose="probe_gen", temperature=0.7)
        if res.value is None:
            print(f"  {pid}: FAILED ({res.error})")
            continue
        problems = auto_check(spec, res.value)
        have[pid] = build(spec, res.value, problems)
        print(f"  {pid} {topic:<14} {'OK' if not problems else 'CHECK: ' + '; '.join(problems)}")
        data["conversations"] = [have[s[0]] for s in SPECS if s[0] in have]
        OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    flagged = sum(1 for c in data["conversations"] if c["auto_check"])
    print(f"\n{len(data['conversations'])}/{len(SPECS)} conversations in {OUT.name}; {flagged} flagged for review")
    return 0


if __name__ == "__main__":
    sys.exit(main())
