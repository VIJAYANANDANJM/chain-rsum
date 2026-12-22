"""LLM-as-judge for a finished run (using a separate model from generation).

    python -m eval.judge --run-id <id> --mode single     # 1-100 per reply (Table B.16)
    python -m eval.judge --run-id <id> --mode pairwise --a chainrsum --b rsum  # Table B.17
    python -m eval.judge --run-id <id> --mode qa         # binary answer correctness (QA runs)
    python -m eval.judge --run-id <id> --mode audit --max 20  # memory statement audit

Results are written incrementally (resumable JSONL in the run directory) and summarized
into `judge_summary.json`, which `rescore_run_dir()` / `evaluate_run()` merges into
`summary.json` and `report.md`. Pairwise judging asks in BOTH presentation orders to
cancel position bias: a side wins only if both orders agree, otherwise it is scored a tie.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from app.dialogue import render_turns
from app.llm.base import LLMError
from app.llm.json_utils import chat_json
from app.prompts import render

from .datasets import load_dataset
from .runner import _read_jsonl
from .stats import bootstrap_ci

_SCORE = re.compile(r"\[\[\s*(\d{1,3})\s*\]\]")


# --------------------------------------------------------------- parsing
def parse_score(text: str, lo: int = 1, hi: int = 100) -> int | None:
    m = _SCORE.findall(text or "")
    if not m:
        return None
    v = int(m[-1])
    return v if lo <= v <= hi else None


def pairwise_outcome(first: int | None, second: int | None) -> str:
    """Combine swapped judgements (`first`: A as 1 vs B as 2; `second`: B as 1 vs A as 2)."""
    if first is None or second is None:
        return "tie"
    a_first = first in (1, 2)
    a_second = second in (3, 4)
    if a_first and a_second:
        return "a"
    if not a_first and not a_second:
        return "b"
    return "tie"


# -------------------------------------------------------------- helpers
def _item_id(row: dict) -> str:
    return str(row.get("item_id", row.get("turn_idx", "")))


def _load(out: Path):
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    dataset = cfg.get("dataset", "msc")
    samples = load_dataset(
        dataset,
        session=cfg.get("session", 5),
        n=cfg.get("n"),
        reviewed_only=bool(cfg.get("reviewed_only", False)),
        categories=cfg.get("categories"),
    )
    by_id = {s.id: s for s in samples}
    rows = [r for r in _read_jsonl(out / "predictions.jsonl") if "prediction" in r and "error" not in r]
    return cfg, by_id, rows


def _context(by_id: dict, row: dict) -> tuple[str, str]:
    s = by_id.get(row["dialog_id"])
    if s is None:
        return str(row.get("query", row.get("question", ""))), ""
    tid = row.get("turn_idx")
    tg = next((t for t in s.targets() if t.turn_idx == tid or str(t.turn_idx) == _item_id(row)), None)
    dialog = render_turns(tg.context) if tg else str(row.get("query", row.get("question", "")))
    raw_personas = (s.meta or {}).get("personas")
    if isinstance(raw_personas, list):
        # MSC stores [[speaker1_lines], [speaker2_lines]] or flat list of strings
        flat = [
            p if isinstance(p, str) else "; ".join(str(x) for x in p)
            for p in raw_personas
        ]
        persona = "\n".join(x for x in flat if x)
    elif isinstance(raw_personas, str):
        persona = raw_personas
    else:
        persona = ""
    return dialog, persona


def _append(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _call(judge, prompt: str, purpose: str) -> str:
    return judge.chat([{"role": "user", "content": prompt}], temperature=0.0, purpose=purpose).text


# ---------------------------------------------------------------- modes
def judge_single(judge, out: Path, max_items: int = 0, log=print) -> None:
    _, by_id, rows = _load(out)
    path = out / "judge_single.jsonl"
    done = {(r["engine"], r["dialog_id"], str(r["item_id"])) for r in _read_jsonl(path)}
    todo = [r for r in rows if (r["engine"], r["dialog_id"], _item_id(r)) not in done]
    for r in todo[: max_items or None]:
        dialog, persona = _context(by_id, r)
        try:
            text = _call(
                judge,
                render("judge_single", dialog=dialog, persona=persona or "(not given)", response=r["prediction"]),
                "judge_single",
            )
        except LLMError as e:
            log(f"  ! judge error: {e}")
            if e.status == 429:
                break
            continue
        _append(path, {
            "engine": r["engine"],
            "dialog_id": r["dialog_id"],
            "item_id": _item_id(r),
            "score": parse_score(text),
            "raw": text[-400:],
        })


def judge_pairwise(judge, out: Path, a: str, b: str, max_items: int = 0, log=print) -> None:
    _, by_id, rows = _load(out)
    by: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by[(r["dialog_id"], _item_id(r))][r["engine"]] = r
    path = out / "judge_pairwise.jsonl"
    done = {(r["a"], r["b"], r["dialog_id"], str(r["item_id"])) for r in _read_jsonl(path)}
    pairs = [(k, v) for k, v in by.items() if a in v and b in v and (a, b, *k) not in done]
    for (dlg, item), v in pairs[: max_items or None]:
        dialog, persona = _context(by_id, v[a])
        opts: list[int | None] = []
        try:
            for r1, r2 in ((v[a], v[b]), (v[b], v[a])):
                text = _call(
                    judge,
                    render(
                        "judge_pairwise",
                        dialog=dialog,
                        persona=persona or "(not given)",
                        response1=r1["prediction"],
                        response2=r2["prediction"],
                    ),
                    "judge_pairwise",
                )
                opts.append(parse_score(text, 1, 4))
        except LLMError as e:
            log(f"  ! judge error: {e}")
            if e.status == 429:
                break
            continue
        _append(path, {
            "a": a, "b": b, "dialog_id": dlg, "item_id": item,
            "options": opts, "winner": pairwise_outcome(*opts),
        })


def judge_qa(judge, out: Path, max_items: int = 0, log=print) -> None:
    _, _, rows = _load(out)
    path = out / "judge_qa.jsonl"
    done = {(r["engine"], r["dialog_id"], str(r["item_id"])) for r in _read_jsonl(path)}
    todo = [r for r in rows if (r["engine"], r["dialog_id"], _item_id(r)) not in done]

    def validate(x):
        if not isinstance(x.get("correct"), bool):
            raise ValueError("need boolean 'correct'")
        return {"correct": x["correct"], "reason": str(x.get("reason", ""))[:200]}

    for r in todo[: max_items or None]:
        question = r.get("query") or r.get("question") or ""
        ts = r.get("trace_summary") or {}
        try:
            res = chat_json(
                judge,
                [{"role": "user", "content": render(
                    "judge_qa", question=question, reference=r["reference"], prediction=r["prediction"],
                )}],
                validate=validate,
                fallback={"correct": None, "reason": "judge failed"},
                schema_hint='{"correct": true|false, "reason": "..."}',
                purpose="judge_qa",
            )
        except LLMError as e:
            log(f"  ! judge error: {e}")
            if e.status == 429:
                break
            continue
        _append(path, {
            "engine": r["engine"],
            "dialog_id": r["dialog_id"],
            "item_id": _item_id(r),
            "category": r.get("qa_category") or r.get("category"),
            "stop_reason": r.get("stop_reason") or ts.get("stop_reason"),
            "correct": res.value["correct"],
            "reason": res.value["reason"],
        })


def _memory_text(engine: str, state: dict) -> str:
    del engine
    if "memory" in state:  # Rsum
        return str(state["memory"] or "")
    if "chains" in state:  # ChainRsum: newest version of active leaf categories
        status = {c["name"]: c.get("status", "active") for c in state.get("categories", [])}
        return "\n".join(
            f"[{cat}] {chain[-1]['text']}"
            for cat, chain in state["chains"].items()
            if chain and status.get(cat, "active") == "active"
        )
    if "facts" in state:  # FlatRAGEngine
        return "\n".join(str(f.get("text", "")) for f in state.get("facts", []) if f.get("text"))
    return ""


def judge_audit(judge, out: Path, max_items: int = 20, log=print) -> None:
    _, by_id, _ = _load(out)
    path = out / "judge_audit.jsonl"
    done = {(r["engine"], r["dialog_id"]) for r in _read_jsonl(path)}
    mems = [m for m in _read_jsonl(out / "memories.jsonl") if (m["engine"], m["dialog_id"]) not in done]
    seen: set[tuple[str, str]] = set()

    def validate(x):
        st = [{"text": str(s["text"]), "label": str(s["label"]).lower()} for s in x["statements"]]
        if any(s["label"] not in ("correct", "fabricated", "incorrect") for s in st):
            raise ValueError("bad label")
        return {"statements": st, "missing": [str(m) for m in x.get("missing", [])][:5]}

    for m in mems:
        key = (m["engine"], m["dialog_id"])
        if key in seen or m["dialog_id"] not in by_id or (max_items and len(seen) >= max_items):
            continue
        seen.add(key)
        memory = _memory_text(m["engine"], m.get("state") or {})
        if not memory:
            continue
        conv = "\n\n".join(
            f"(Session {s.session_id})\n{render_turns(s.turns)}"
            for s in by_id[m["dialog_id"]].past_sessions
        )
        try:
            res = chat_json(
                judge,
                [{"role": "user", "content": render("judge_audit", conversations=conv, memory=memory)}],
                validate=validate,
                fallback=None,
                schema_hint='{"statements": [...], "missing": [...]}',
                purpose="judge_audit",
            )
        except LLMError as e:
            log(f"  ! judge error: {e}")
            if e.status == 429:
                break
            continue
        if res.value is None:
            continue
        _append(path, {"engine": m["engine"], "dialog_id": m["dialog_id"], **res.value})


# --------------------------------------------------------------- summary
def summarize_judgements(out: Path) -> dict:
    s: dict = {}
    single = _read_jsonl(out / "judge_single.jsonl")
    if single:
        groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in single:
            if r.get("score") is not None:
                groups[r["engine"]][r["dialog_id"]].append(float(r["score"]))
        s["single"] = {
            e: dict(zip(("mean", "lo", "hi"), (round(x, 2) for x in bootstrap_ci(g))))
            | {"n": sum(len(v) for v in g.values())}
            for e, g in groups.items()
        }
    pair = _read_jsonl(out / "judge_pairwise.jsonl")
    if pair:
        agg: dict[str, dict] = defaultdict(lambda: {"a": 0, "b": 0, "tie": 0})
        for r in pair:
            agg[f"{r['a']} vs {r['b']}"][r["winner"]] += 1
        s["pairwise"] = {
            k: v | {"n": sum(v.values()), "a_win_rate": round(v["a"] / max(1, sum(v.values())), 3)}
            for k, v in agg.items()
        }
    qa = _read_jsonl(out / "judge_qa.jsonl")
    if qa:
        by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in qa:
            if r.get("correct") is not None:
                by[r["engine"]][r.get("category") or "?"].append(1.0 if r["correct"] else 0.0)
        s["qa"] = {
            e: {
                "accuracy": round(100.0 * sum(sum(v) for v in c.values()) / max(1, sum(len(v) for v in c.values())), 2),
                "by_category": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(c.items())},
            }
            for e, c in by.items()
        }
        stopped = [r for r in qa if r.get("stop_reason") == "sufficient" and r.get("correct") is not None]
        if stopped:
            s["qa_premature_stop_rate"] = round(
                100.0 * sum(1 for r in stopped if not r["correct"]) / len(stopped), 2,
            )
    audit = _read_jsonl(out / "judge_audit.jsonl")
    if audit:
        agg2: dict[str, dict] = defaultdict(lambda: {
            "statements": 0, "fabricated": 0, "incorrect": 0, "missing": 0, "memories": 0,
        })
        for r in audit:
            a = agg2[r["engine"]]
            a["memories"] += 1
            a["statements"] += len(r["statements"])
            a["fabricated"] += sum(1 for x in r["statements"] if x["label"] == "fabricated")
            a["incorrect"] += sum(1 for x in r["statements"] if x["label"] == "incorrect")
            a["missing"] += len(r.get("missing") or [])
        s["audit"] = {
            e: v | {
                "fabricated_pct": round(100.0 * v["fabricated"] / max(1, v["statements"]), 2),
                "incorrect_pct": round(100.0 * v["incorrect"] / max(1, v["statements"]), 2),
                "missing_per_memory": round(v["missing"] / max(1, v["memories"]), 2),
            }
            for e, v in agg2.items()
        }
    (out / "judge_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    return s


def main() -> int:
    from app.config import get_settings
    from app.llm.factory import make_llm

    from .runner import rescore_run_dir

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--mode", required=True, choices=["single", "pairwise", "qa", "audit"])
    ap.add_argument("--a", help="pairwise: engine A (e.g. chainrsum)")
    ap.add_argument("--b", help="pairwise: engine B (e.g. rsum)")
    ap.add_argument("--max", type=int, default=0, help="max items this call (0 = all)")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    a = ap.parse_args()
    s = get_settings()
    out = s.data_dir / "runs" / a.run_id
    if not (out / "config.json").exists():
        raise SystemExit(f"no run directory {out}")
    judge = make_llm(a.provider or s.judge_provider, a.model or s.judge_model)
    print(f"judge: {judge.provider}/{judge.model}")
    if a.mode == "single":
        judge_single(judge, out, a.max)
    elif a.mode == "pairwise":
        if not (a.a and a.b):
            raise SystemExit("--a and --b are required for pairwise")
        judge_pairwise(judge, out, a.a, a.b, a.max)
    elif a.mode == "qa":
        judge_qa(judge, out, a.max)
    else:
        judge_audit(judge, out, a.max or 20)
    print(json.dumps(summarize_judgements(out), indent=2))
    rescore_run_dir(out, quiet=True)
    return 0


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())

