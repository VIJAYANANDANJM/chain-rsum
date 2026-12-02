"""Summaries for a run directory: summary.json, summary.md and predictions.csv.

    python -m eval.report --run-id msc-s5-n10-paper-openai_gpt-oss-120b

- response task (msc, carecall): F1, BLEU-1/2 (x100) per engine, F1 with a 95% CI;
- qa task (locomo, probes): accuracy (= gold answer contained in the reply; abstention
  for unanswerable questions), exact match and token F1, overall and per category;
- efficiency for both: memory tokens, LLM calls and prompt tokens per reply;
- pairwise: paired difference of the main metric between every two engines, with a
  95% CI resampling dialogues, and whether it excludes zero.
LLM-judge scores (eval/judge.py) are added by `merge_judge` when judge files exist.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from .metrics import bleu, f1, score_qa_item
from .stats import bootstrap_ci, paired_diff, significant

MAIN_METRIC = {"response": "f1", "qa": "accuracy"}


def _item_scores(r: dict, task: str) -> dict:
    if task == "response":
        return {"f1": 100 * f1(r["prediction"], r["reference"]),
                "bleu1": 100 * bleu(r["prediction"], r["reference"], 1),
                "bleu2": 100 * bleu(r["prediction"], r["reference"], 2)}
    s = score_qa_item(r["prediction"], r["reference"], bool(r.get("unanswerable")))
    return {"accuracy": 100 * s["contains"], "em": 100 * s["em"], "f1": 100 * s["f1"]}


def _ci(rows: list[dict], key: str) -> dict:
    groups: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        groups[r["dialog_id"]].append(r["_s"][key])
    mean, lo, hi = bootstrap_ci(groups)
    return {"mean": round(mean, 2), "ci": [round(lo, 2), round(hi, 2)]}


def _block(rows: list[dict], task: str) -> dict:
    n = len(rows)
    keys = ["f1", "bleu1", "bleu2"] if task == "response" else ["accuracy", "em", "f1"]
    out: dict = {"n": n, "dialogs": len({r["dialog_id"] for r in rows})}
    for k in keys:
        out[k] = _ci(rows, k) if k == MAIN_METRIC[task] else round(sum(r["_s"][k] for r in rows) / n, 2)
    out["avg_memory_tokens"] = round(sum(r.get("memory_tokens", 0) for r in rows) / n, 1)
    out["avg_llm_calls"] = round(sum((r.get("usage") or {}).get("total_calls", 0) for r in rows) / n, 2)
    out["avg_prompt_tokens"] = round(sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in rows) / n, 1)
    if task == "response":
        out["avg_pred_words"] = round(sum(len(r["prediction"].split()) for r in rows) / n, 1)
        out["avg_ref_words"] = round(sum(len(r["reference"].split()) for r in rows) / n, 1)
    else:
        out["retrieval"] = retrieval_stats(rows)
    return out


def retrieval_stats(rows: list[dict]) -> dict:
    """QA retrieval analysis (E3). For items with known evidence sessions:
    - evidence_hit: a retrieved node/utterance was written in an evidence session
      (e.g. the OLD version for "previous" questions);
    - evidence_reach: a retrieved item was written at/after the earliest evidence session
      (cumulative ChainRsum nodes carry earlier facts forward).
    Also: share answered with no memory, and ChainRsum stop reasons."""
    with_ev = [r for r in rows if r.get("evidence_sessions")]

    def sids(r):
        out = []
        for i in r.get("retrieved") or []:
            try:
                out.append(int(str(i.get("session_id")).split(".")[0].lstrip("cs")))
            except (TypeError, ValueError):
                continue
        return out

    hit = [any(s in r["evidence_sessions"] for s in sids(r)) for r in with_ev]
    reach = [any(s >= min(r["evidence_sessions"]) for s in sids(r)) for r in with_ev]
    stops: dict[str, int] = defaultdict(int)
    for r in rows:
        if r.get("stop_reason"):
            stops[r["stop_reason"]] += 1
    n = len(rows)
    return {"n_with_evidence": len(with_ev),
            "evidence_hit": round(100 * sum(hit) / len(hit), 1) if hit else None,
            "evidence_reach": round(100 * sum(reach) / len(reach), 1) if reach else None,
            "no_memory_pct": round(100 * sum(1 for r in rows if not r.get("retrieved")) / n, 1),
            "avg_items_retrieved": round(sum(len(r.get("retrieved") or []) for r in rows) / n, 2),
            "stop_reasons": dict(sorted(stops.items()))}


def summarize(rows: list[dict], task: str | None = None, engine_order: list[str] | None = None) -> dict:
    ok = [r for r in rows if "error" not in r and "prediction" in r]
    task = task or (ok[0].get("task") if ok else None) or "response"
    for r in ok:
        r["_s"] = _item_scores(r, task)
    by_engine: dict[str, list[dict]] = defaultdict(list)
    for r in ok:
        by_engine[r["engine"]].append(r)
    order = [e for e in (engine_order or []) if e in by_engine] + sorted(set(by_engine) - set(engine_order or []))
    engines = {}
    for eng in order:
        rs = by_engine[eng]
        block = _block(rs, task)
        if task == "qa":
            cats: dict[str, list[dict]] = defaultdict(list)
            for r in rs:
                cats[r.get("category") or "?"].append(r)
            block["by_category"] = {c: _block(v, task) for c, v in sorted(cats.items())}
        engines[eng] = block
    main = MAIN_METRIC[task]
    per: dict[str, dict[str, dict[str, float]]] = {
        e: {} for e in order}
    for r in ok:
        per[r["engine"]].setdefault(r["dialog_id"], {})[str(r.get("item_id", r.get("turn_idx")))] = r["_s"][main]
    pairwise = []
    for a, b in combinations(order, 2):
        mean, lo, hi, n = paired_diff(per[a], per[b])
        if n:
            pairwise.append({"a": a, "b": b, "metric": main, "diff": round(mean, 2),
                             "ci": [round(lo, 2), round(hi, 2)], "n": n, "significant": significant(lo, hi)})
    for r in ok:
        r.pop("_s", None)
    return {"task": task, "main_metric": main, "engines": engines, "pairwise": pairwise,
            "errors": sum(1 for r in rows if "error" in r)}


def _fmt(v) -> str:
    if isinstance(v, dict) and "mean" in v:
        return f"{v['mean']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def format_summary(summary: dict) -> str:
    task, engines = summary["task"], summary["engines"]
    if not engines:
        return "_No predictions yet._"
    cols = (["n", "dialogs", "f1", "bleu1", "bleu2", "avg_memory_tokens", "avg_llm_calls", "avg_pred_words",
             "avg_ref_words"] if task == "response" else
            ["n", "dialogs", "accuracy", "em", "f1", "avg_memory_tokens", "avg_llm_calls"])
    head = {"f1": "F1 (95% CI)" if task == "response" else "F1", "bleu1": "BLEU-1", "bleu2": "BLEU-2",
            "accuracy": "Accuracy (95% CI)", "em": "EM", "avg_memory_tokens": "mem tokens",
            "avg_llm_calls": "LLM calls", "avg_pred_words": "pred words", "avg_ref_words": "ref words"}
    lines = [f"### Results ({task})", "", "| engine | " + " | ".join(head.get(c, c) for c in cols) + " |",
             "|---|" + "---|" * len(cols)]
    for eng, m in engines.items():
        lines.append(f"| {eng} | " + " | ".join(_fmt(m.get(c, "")) for c in cols) + " |")
    if task == "qa":
        cats = sorted({c for m in engines.values() for c in m.get("by_category", {})})
        lines += ["", "### Accuracy by category", "", "| category | " + " | ".join(engines) + " |",
                  "|---|" + "---|" * len(engines)]
        for c in cats:
            row = []
            for m in engines.values():
                b = m.get("by_category", {}).get(c)
                row.append(f"{b['accuracy']['mean']:.1f} (n={b['n']})" if b else "-")
            lines.append(f"| {c} | " + " | ".join(row) + " |")
    if task == "qa":
        lines += ["", "### Retrieval", "", "| engine | evidence hit % | evidence reach % | no memory % | items | stop reasons |",
                  "|---|---|---|---|---|---|"]
        for eng, m in engines.items():
            rt = m.get("retrieval", {})
            lines.append(f"| {eng} | {rt.get('evidence_hit')} | {rt.get('evidence_reach')} | {rt.get('no_memory_pct')} | "
                         f"{rt.get('avg_items_retrieved')} | {rt.get('stop_reasons') or '-'} |")
    if summary["pairwise"]:
        lines += ["", f"### Pairwise difference in {summary['main_metric']} (A - B, 95% CI)", "",
                  "| A | B | diff | CI | items | significant |", "|---|---|---|---|---|---|"]
        for p in summary["pairwise"]:
            lines.append(f"| {p['a']} | {p['b']} | {p['diff']:+.2f} | [{p['ci'][0]:+.2f}, {p['ci'][1]:+.2f}] | "
                         f"{p['n']} | {'yes' if p['significant'] else 'no'} |")
    if summary.get("judge"):
        lines += ["", "### LLM judge", "", "```", json.dumps(summary["judge"], indent=2), "```"]
    if summary["errors"]:
        lines += ["", f"{summary['errors']} predictions failed with errors (see predictions.jsonl)."]
    return "\n".join(lines)


def predictions_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    cols = ["engine", "dialog_id", "item_id", "category", "question", "reference", "prediction",
            "memory_tokens", "llm_calls", "prompt_tokens", "stop_reason", "error"]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in rows:
        u = r.get("usage") or {}
        w.writerow({**{c: r.get(c, "") for c in cols}, "item_id": r.get("item_id", r.get("turn_idx")),
                    "llm_calls": u.get("total_calls", ""), "prompt_tokens": u.get("prompt_tokens", "")})
    return buf.getvalue()


def write_report(out: Path) -> dict:
    from .runner import read_jsonl
    rows = read_jsonl(out / "predictions.jsonl")
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8")) if (out / "config.json").exists() else {}
    summary = summarize(rows, task=cfg.get("task"), engine_order=cfg.get("engines"))
    judge_path = out / "judge_summary.json"
    if judge_path.exists():
        summary["judge"] = json.loads(judge_path.read_text(encoding="utf-8"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(format_summary(summary) + "\n", encoding="utf-8")
    (out / "predictions.csv").write_text(predictions_csv(rows), encoding="utf-8")
    return summary


def main() -> int:
    from app.config import get_settings
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    out = get_settings().data_dir / "runs" / a.run_id
    if not out.exists():
        raise SystemExit(f"no run directory {out}")
    print(format_summary(write_report(out)))
    return 0


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
