"""Headless benchmark runner (resumable).

    python -m eval.runner --dataset msc --session 5 --n 20 --engines rsum,context_only
    python -m eval.runner ... --run-id my-run          # re-run the same id to resume

For each dialogue and engine: write all past sessions into a fresh engine, then
generate every target assistant turn of the evaluation session. Each prediction is
appended to data/runs/<run_id>/predictions.jsonl as soon as it is made, so an
interrupted run (rate limit, daily quota, Ctrl+C) resumes where it stopped.
Rebuilding memory on resume is free: those LLM calls come from the response cache.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.engines import make_engine, parse_engine_name
from app.llm.base import LLMError
from app.llm.factory import make_embedder, make_llm
from app.llm.meter import metered
from app.llm.retry import set_quota_wait
from app.trace import Trace

from .datasets import load_dataset
from .metrics import score_pairs

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


class QuotaExhausted(RuntimeError):
    pass


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _append(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def summarize(rows: list[dict]) -> dict:
    by_engine: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if "error" not in r:
            by_engine[r["engine"]].append(r)
    out = {}
    for eng, rs in sorted(by_engine.items()):
        m = score_pairs([r["prediction"] for r in rs], [r["reference"] for r in rs])
        n = len(rs)
        m.update({
            "dialogs": len({r["dialog_id"] for r in rs}),
            "avg_memory_tokens": sum(r["memory_tokens"] for r in rs) / n,
            "avg_llm_calls_per_reply": sum(r["usage"]["total_calls"] for r in rs) / n,
            "avg_prompt_tokens_per_reply": sum(r["usage"]["prompt_tokens"] for r in rs) / n,
        })
        out[eng] = m
    return out


def print_summary(summary: dict) -> None:
    hdr = f"{'engine':<14}{'n':>5}{'dlg':>5}{'F1':>8}{'BLEU-1':>8}{'BLEU-2':>8}{'mem tok':>9}{'calls':>7}{'pred w':>8}{'ref w':>7}"
    print(hdr + "\n" + "-" * len(hdr))
    for eng, m in summary.items():
        print(f"{eng:<14}{m['n']:>5}{m['dialogs']:>5}{m['f1']:>8.2f}{m['bleu1']:>8.2f}{m['bleu2']:>8.2f}"
              f"{m['avg_memory_tokens']:>9.0f}{m['avg_llm_calls_per_reply']:>7.2f}"
              f"{m['avg_pred_words']:>8.1f}{m['avg_ref_words']:>7.1f}")


def run(args) -> int:
    s = get_settings()
    set_quota_wait(args.quota_wait_hours * 3600)
    llm = make_llm(args.provider, args.model)
    engines = args.engines.split(",")
    for e in engines:
        try:
            parse_engine_name(e)
        except ValueError as err:
            raise SystemExit(str(err)) from None

    # One shared embedder (and judge-log run id) for all ChainRsum engine instances.
    needs_emb = any(parse_engine_name(e)[0] == "chainrsum" for e in engines)
    emb = make_embedder() if needs_emb else None

    run_id = args.run_id or (f"{args.dataset}-s{args.session}-n{args.n}-{args.style}-"
                             f"{llm.model.replace('/', '_')}")
    out = s.data_dir / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"
    cfg_path = out / "config.json"
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps({
            "run_id": run_id, "dataset": args.dataset, "session": args.session, "n": args.n,
            "max_targets": args.max_targets, "engines": engines, "style": args.style,
            "provider": llm.provider, "model": llm.model,
            "reasoning_effort": s.llm_reasoning_effort, "temperature": 0.0,
            "embed_model": emb.model if emb else None,
            "git_commit": _git_commit(),
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, indent=2), encoding="utf-8")
    else:
        prev = json.loads(cfg_path.read_text(encoding="utf-8"))
        for k, now in (("model", llm.model), ("style", args.style)):
            if prev.get(k, "paper" if k == "style" else None) != now:
                raise SystemExit(f"run {run_id} was made with {k}={prev.get(k)!r}, not {now!r}")

    done = {(r["engine"], r["dialog_id"], r["turn_idx"]) for r in _read_jsonl(pred_path)}
    samples = load_dataset(args.dataset, session=args.session, n=args.n)
    print(f"run {run_id}: {len(samples)} dialogs x {engines} | {llm.provider}/{llm.model} "
          f"| {len(done)} predictions already done\n-> {out}")

    t_start = time.time()
    try:
        for di, sample in enumerate(samples, 1):
            targets = sample.targets()
            if args.max_targets:
                targets = targets[:args.max_targets]
            for eng_name in engines:
                todo = [t for t in targets if (eng_name, sample.id, t.turn_idx) not in done]
                if not todo:
                    continue
                kw = {"embedder": emb, "run_id": run_id} if eng_name.startswith("chainrsum") else {}
                engine = make_engine(eng_name, llm, style=args.style, **kw)
                try:
                    with metered() as wm:
                        for sess in sample.past_sessions:
                            engine.write(sess, Trace())
                except LLMError as e:
                    if e.status == 429:
                        raise QuotaExhausted(str(e)) from None
                    print(f"  ! {sample.id} {eng_name}: write failed: {e}")
                    continue
                _append(out / "memories.jsonl", {"engine": eng_name, "dialog_id": sample.id,
                                                 "state": engine.get_state(),
                                                 "write_usage": wm.summary()})
                for t in todo:
                    try:
                        reply = engine.respond(t.context)
                    except LLMError as e:
                        if e.status == 429:
                            raise QuotaExhausted(str(e)) from None
                        _append(pred_path, {"engine": eng_name, "dialog_id": sample.id,
                                            "turn_idx": t.turn_idx, "error": str(e)})
                        continue
                    _append(pred_path, {
                        "engine": eng_name, "dialog_id": sample.id, "turn_idx": t.turn_idx,
                        "query": t.context[-1].text, "reference": t.reference,
                        "prediction": reply.text, "memory_tokens": reply.retrieval.tokens,
                        "usage": reply.usage,
                    })
                    done.add((eng_name, sample.id, t.turn_idx))
            print(f"  [{di}/{len(samples)}] {sample.id} done "
                  f"({len(done)} predictions, {time.time() - t_start:.0f}s)", flush=True)
    except QuotaExhausted as e:
        print(f"\nStopped: provider quota/rate limit exhausted ({e}).\n"
              f"Resume later with the same command (--run-id {run_id}).")
    except KeyboardInterrupt:
        print(f"\nInterrupted. Resume with --run-id {run_id}.")

    rows = _read_jsonl(pred_path)
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print()
    print_summary(summary)
    errors = sum(1 for r in rows if "error" in r)
    if errors:
        print(f"\n{errors} predictions failed with errors (see predictions.jsonl)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="msc", choices=["msc", "carecall"])
    ap.add_argument("--session", type=int, default=5)
    ap.add_argument("--n", type=int, default=20, help="number of dialogues")
    ap.add_argument("--max-targets", type=int, default=0, help="cap targets per dialogue (0 = all)")
    ap.add_argument("--engines", default="rsum",
                    help="comma list: rsum, context_only, chainrsum, chainrsum:V4 ...")
    ap.add_argument("--style", default="paper", choices=["paper", "chat"],
                    help="paper = verbatim paper prompts; chat = add a short-reply system message")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--run-id")
    ap.add_argument("--quota-wait-hours", type=float, default=6.0,
                    help="max hours one request may wait for a daily quota to refill (0 = stop)")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
