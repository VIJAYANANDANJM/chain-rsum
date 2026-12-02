"""Headless benchmark runner (resumable). Used by the CLI and by the Eval page.

    python -m eval.runner --dataset msc --n 10 --engines rsum,chainrsum
    python -m eval.runner --dataset locomo --n 2 --max-questions 50 --engines rsum,chainrsum,bm25
    python -m eval.runner --dataset probes --engines rsum,chainrsum,chainrsum:V9-SPEC --dry-run
    python -m eval.runner ... --run-id my-run          # same id resumes

Two tasks:
- response (msc, carecall): write sessions 1..N-1, then generate every target assistant
  turn of the evaluation session given the dialogue so far (paper protocol);
- qa (locomo, probes): write all sessions, then ask each question in a fresh context.

Each prediction is appended to data/runs/<run_id>/predictions.jsonl as soon as it is made,
so an interrupted run resumes where it stopped (memory is rebuilt from the response cache
at no cost). Results: summary.json / summary.md / predictions.csv (see eval/report.py).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from app.config import get_settings
from app.dialogue import USER, Turn
from app.engines import make_engine, parse_engine_name
from app.llm.base import LLMError
from app.llm.meter import metered
from app.llm.retry import set_quota_wait
from app.trace import Trace

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

TASKS = {"msc": "response", "carecall": "response", "locomo": "qa", "probes": "qa"}


class QuotaExhausted(RuntimeError):
    pass


@dataclass
class RunConfig:
    dataset: str = "msc"
    engines: list[str] = field(default_factory=lambda: ["rsum", "chainrsum"])
    n: int = 10                       # dialogues / conversations
    session: int = 5                  # response task: evaluation session
    max_targets: int = 0              # response task: cap per dialogue (0 = all)
    max_questions: int = 0            # qa task: cap per conversation (0 = all)
    categories: list[str] | None = None  # qa task: only these categories
    include_adversarial: bool = True  # locomo
    reviewed_only: bool = False       # probes
    style: str = "paper"
    provider: str | None = None
    model: str | None = None
    run_id: str | None = None

    @property
    def task(self) -> str:
        return TASKS[self.dataset]


@dataclass
class WorkItem:
    item_id: str
    context: list[Turn]
    reference: str
    category: str
    question: str
    unanswerable: bool = False
    evidence_sessions: list = field(default_factory=list)


@dataclass
class WorkSample:
    id: str
    sessions: list
    items: list[WorkItem]
    persona: str = ""                 # speakers' personality (for the paper's judge prompts)


def _persona(meta: dict) -> str:
    """MSC: the two speakers' persona lists; CareCall: the gold memory of the user."""
    p = meta.get("personas")
    if p and len(p) == 2:
        return f"User: {' '.join(p[0])}\nAssistant: {' '.join(p[1])}"
    gold = meta.get("gold_summary") or []
    return f"User: {' '.join(gold)}" if gold else ""


# --------------------------------------------------------------- loading
def load_work(cfg: RunConfig) -> list[WorkSample]:
    if cfg.task == "response":
        from .datasets import load_dataset
        out = []
        for s in load_dataset(cfg.dataset, session=cfg.session, n=cfg.n):
            tg = s.targets()[: cfg.max_targets or None]
            out.append(WorkSample(s.id, s.past_sessions, [
                WorkItem(str(t.turn_idx), t.context, t.reference, "response", t.context[-1].text)
                for t in tg], persona=_persona(s.meta)))
        return out
    if cfg.dataset == "locomo":
        from .datasets.locomo import load_locomo
        samples = load_locomo(n=cfg.n, include_adversarial=cfg.include_adversarial,
                              max_questions=cfg.max_questions or None, categories=cfg.categories)
    else:
        from .datasets.probes import load_probes
        samples = load_probes(n=cfg.n, reviewed_only=cfg.reviewed_only)
        for s in samples:
            if cfg.categories:
                s.questions = [q for q in s.questions if q.category in cfg.categories]
            s.questions = s.questions[: cfg.max_questions or None]
    return [WorkSample(s.id, s.sessions, [
        WorkItem(q.id, [Turn(USER, q.question)], q.answer, q.category, q.question, q.unanswerable,
                 q.evidence_sessions)
        for q in s.questions]) for s in samples]


# ------------------------------------------------------------------ utils
def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _append(path: Path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def item_key(row: dict) -> tuple:
    """Rows from older runs used 'turn_idx' instead of 'item_id'."""
    return row["engine"], row["dialog_id"], str(row.get("item_id", row.get("turn_idx")))


def default_run_id(cfg: RunConfig, model: str) -> str:
    extra = f"-s{cfg.session}" if cfg.task == "response" else ""
    return f"{cfg.dataset}{extra}-n{cfg.n}-{cfg.style}-{model.replace('/', '_')}"


def _write_progress(out: Path, **data) -> None:
    p = out / "progress.json"
    cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    cur.update(data, updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    p.write_text(json.dumps(cur, indent=2), encoding="utf-8")


# -------------------------------------------------------------------- run
def run(cfg: RunConfig, llm, embedder, out: Path, *, samples: list[WorkSample] | None = None,
        should_stop: Callable[[], bool] | None = None, log: Callable[[str], None] = print) -> dict:
    """Execute (or resume) a run into `out`. Returns the summary (also written to disk)."""
    from .report import write_report

    for e in cfg.engines:
        parse_engine_name(e)  # validate early
    out.mkdir(parents=True, exist_ok=True)
    s = get_settings()
    cfg_path = out / "config.json"
    if cfg_path.exists():
        prev = json.loads(cfg_path.read_text(encoding="utf-8"))
        for k, now in (("model", llm.model), ("style", cfg.style), ("dataset", cfg.dataset)):
            if prev.get(k, "paper" if k == "style" else None) != now:
                raise ValueError(f"run {out.name} was made with {k}={prev.get(k)!r}, not {now!r}")
    else:
        cfg_path.write_text(json.dumps(asdict(cfg) | {
            "task": cfg.task, "provider": llm.provider, "model": llm.model,
            "reasoning_effort": s.llm_reasoning_effort, "temperature": 0.0,
            "embed_model": getattr(embedder, "model", None), "git_commit": _git_commit(),
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2),
            encoding="utf-8")

    pred_path = out / "predictions.jsonl"
    done = {item_key(r) for r in read_jsonl(pred_path)}
    samples = samples if samples is not None else load_work(cfg)
    total = sum(len(x.items) for x in samples) * len(cfg.engines)
    _write_progress(out, status="running", total=total, done=len(done), error=None)
    log(f"run {out.name}: {len(samples)} {cfg.dataset} samples x {cfg.engines} | "
        f"{llm.provider}/{llm.model} | {len(done)}/{total} already done")

    status, t0 = "done", time.time()
    try:
        for si, sample in enumerate(samples, 1):
            for spec in cfg.engines:
                todo = [it for it in sample.items if (spec, sample.id, it.item_id) not in done]
                if not todo:
                    continue
                kw = {"embedder": embedder, "run_id": out.name} if spec.startswith("chainrsum") else {}
                engine = make_engine(spec, llm, style=cfg.style, **kw)
                try:
                    with metered() as wm:
                        for sess in sample.sessions:
                            engine.write(sess, Trace())
                except LLMError as e:
                    if e.status == 429:
                        raise QuotaExhausted(str(e)) from None
                    log(f"  ! {sample.id} {spec}: write failed: {e}")
                    continue
                _append(out / "memories.jsonl", {"engine": spec, "dialog_id": sample.id,
                                                 "state": engine.get_state(), "write_usage": wm.summary()})
                for it in todo:
                    if should_stop and should_stop():
                        raise KeyboardInterrupt
                    base = {"engine": spec, "dialog_id": sample.id, "item_id": it.item_id,
                            "task": cfg.task, "category": it.category}
                    try:
                        reply = engine.respond(it.context)
                    except LLMError as e:
                        if e.status == 429:
                            raise QuotaExhausted(str(e)) from None
                        _append(pred_path, base | {"error": str(e)})
                        continue
                    stop = next((ev.get("reason") for ev in reply.trace if ev["type"] == "stop_reason"), None)
                    _append(pred_path, base | {
                        "question": it.question, "reference": it.reference, "prediction": reply.text,
                        "unanswerable": it.unanswerable, "evidence_sessions": it.evidence_sessions,
                        "memory_tokens": reply.retrieval.tokens,
                        "usage": reply.usage, "stop_reason": stop,
                        "retrieved": [{k: i.get(k) for k in ("node_id", "id", "category", "version",
                                                             "session_id", "role")}
                                      for i in reply.retrieval.items]})
                    done.add((spec, sample.id, it.item_id))
                    _write_progress(out, done=len(done))
            log(f"  [{si}/{len(samples)}] {sample.id} ({len(done)}/{total}, {time.time() - t0:.0f}s)")
    except QuotaExhausted as e:
        status = "quota"
        log(f"\nStopped: provider quota exhausted ({e}). Resume later with --run-id {out.name}.")
    except KeyboardInterrupt:
        status = "stopped"
        log(f"\nStopped. Resume with --run-id {out.name}.")
    except Exception as e:  # noqa: BLE001 - record for the Eval page, then re-raise
        _write_progress(out, status="error", error=f"{type(e).__name__}: {e}")
        raise

    summary = write_report(out)
    _write_progress(out, status=status, done=len(done))
    return summary


# -------------------------------------------------------------------- CLI
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="msc", choices=sorted(TASKS))
    ap.add_argument("--n", type=int, default=10, help="number of dialogues / conversations")
    ap.add_argument("--session", type=int, default=5, help="response task: evaluation session")
    ap.add_argument("--max-targets", type=int, default=0, help="response task: targets per dialogue (0 = all)")
    ap.add_argument("--max-questions", type=int, default=0, help="qa task: questions per conversation (0 = all)")
    ap.add_argument("--categories", help="qa task: comma list, e.g. temporal,single-hop or previous,current")
    ap.add_argument("--no-adversarial", action="store_true", help="locomo: skip adversarial questions")
    ap.add_argument("--reviewed-only", action="store_true", help="probes: only reviewed conversations")
    ap.add_argument("--engines", default="rsum,chainrsum",
                    help="comma list: rsum, context_only, bm25, bm25:5, chainrsum, chainrsum:V4, ...")
    ap.add_argument("--style", default="paper", choices=["paper", "chat"],
                    help="paper = verbatim paper prompts; chat = add a short-reply system message")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--run-id")
    ap.add_argument("--dry-run", action="store_true", help="only estimate calls/tokens; no API calls")
    ap.add_argument("--quota-wait-hours", type=float, default=6.0,
                    help="max hours one request may wait for a daily quota to refill (0 = stop)")
    a = ap.parse_args()
    cfg = RunConfig(dataset=a.dataset, engines=[e.strip() for e in a.engines.split(",") if e.strip()],
                    n=a.n, session=a.session, max_targets=a.max_targets, max_questions=a.max_questions,
                    categories=a.categories.split(",") if a.categories else None,
                    include_adversarial=not a.no_adversarial, reviewed_only=a.reviewed_only,
                    style=a.style, provider=a.provider, model=a.model, run_id=a.run_id)
    for e in cfg.engines:
        try:
            parse_engine_name(e)
        except ValueError as err:
            raise SystemExit(str(err)) from None

    from .cost import estimate, format_estimate
    samples = load_work(cfg)
    print(format_estimate(estimate(samples, cfg.engines, cfg.task)))
    if a.dry_run:
        return 0

    from app.llm.factory import make_embedder, make_llm
    set_quota_wait(a.quota_wait_hours * 3600)
    llm = make_llm(cfg.provider, cfg.model)
    emb = make_embedder() if any(e.startswith("chainrsum") for e in cfg.engines) else None
    out = get_settings().data_dir / "runs" / (cfg.run_id or default_run_id(cfg, llm.model))
    summary = run(cfg, llm, emb, out, samples=samples)
    from .report import format_summary
    print("\n" + format_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
