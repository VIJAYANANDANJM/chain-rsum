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
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.dialogue import chunk_session
from app.engines import make_engine, parse_engine_name
from app.llm.base import LLMError
from app.llm.factory import make_embedder, make_llm
from app.llm.meter import metered
from app.llm.retry import set_quota_wait
from app.pipeline.config import ChainRsumConfig, variant as get_variant
from app.trace import Trace

from .annotations import load_annotations
from .cost import estimate as estimate_cost, format_estimate
from .datasets import build_locomo_annotations, build_probes_annotations, load_dataset
from .metrics import DEFAULT_KS, score_pairs
from .report import evaluate_run, predictions_csv, render_markdown_report

TASKS = {
    "probes": "qa",
    "locomo": "qa",
    "msc": "response",
    "carecall": "response",
}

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


def _ranked_retrieval_ids(engine_name: str, trace: list[dict], retrieval_items: list[dict] | None) -> tuple[list[str], list[str]]:
    """Build ranked node IDs and session IDs for evaluation (never alters engine logic)."""
    items = retrieval_items or []
    if engine_name.startswith("rsum"):
        return [], []
    if engine_name == "context_only":
        sids = [str(i.get("id", "")) for i in items if i.get("id")]
        return [], sids
    if not engine_name.startswith("chainrsum"):
        # Lexical / flat dense retrievers (e.g. bm25, flat_rag): rank by score desc if present.
        scored = [
            (float(it["score"]) if "score" in it and it["score"] is not None else float(-idx), idx, it)
            for idx, it in enumerate(items)
        ]
        scored.sort(key=lambda x: (-x[0], x[1]))
        sess_ids: list[str] = []
        seen_s: set[str] = set()
        for _, _, it in scored:
            if it.get("session_id") is not None:
                sid = f"session:{it['session_id']}"
            elif it.get("id"):
                sid = str(it["id"])
            else:
                continue
            if sid not in seen_s:
                seen_s.add(sid)
                sess_ids.append(sid)
        return [], sess_ids

    # ChainRsum / variants: rank scored nodes by cosine desc, then trace/injection order.
    score_map: dict[str, float] = {}
    start_order: list[str] = []
    for ev in trace:
        if ev.get("type") == "anchor":
            for nid, sc in (ev.get("scores") or {}).items():
                score_map[nid] = max(score_map.get(nid, float("-inf")), float(sc))
            for st in ev.get("start") or []:
                nid = st.get("node_id")
                if nid and nid not in start_order:
                    start_order.append(nid)
    expanded_order = [
        ev["node_id"] for ev in trace
        if ev.get("type") == "expand" and ev.get("added") and ev.get("node_id")
    ]
    inj = [e for e in trace if e.get("type") == "memory_injected"]
    injected_nodes = list(inj[-1].get("nodes", [])) if inj else []
    injected_set = set(injected_nodes)

    ranked: list[str] = []
    seen: set[str] = set()
    # First: retrieved/injected nodes with similarity scores, highest score first.
    scored_injected = sorted(
        (nid for nid in (start_order + injected_nodes) if nid in score_map and nid in injected_set),
        key=lambda nid: -score_map[nid],
    )
    for nid in scored_injected + start_order + expanded_order + injected_nodes:
        if nid and nid in injected_set and nid not in seen:
            seen.add(nid)
            ranked.append(nid)
    # Append any lower-ranked scored candidates that were seen in anchor events so
    # Recall@10 / NDCG@10 stay faithful to the ranker only if they were retrieved?
    # Keep strictly to retrieved/injected nodes so unretrieved nodes are NOT credited.
    sess_by_node = {
        str(it["node_id"]): f"session:{it['session_id']}"
        for it in items
        if it.get("node_id") and it.get("session_id") is not None
    }
    sess_ids: list[str] = []
    seen_s: set[str] = set()
    for nid in ranked:
        sid = sess_by_node.get(nid)
        if sid and sid not in seen_s:
            seen_s.add(sid)
            sess_ids.append(sid)
    return ranked, sess_ids


def _trace_summary(
    trace: list[dict],
    *,
    engine_name: str = "chainrsum",
    retrieval_items: list[dict] | None = None,
) -> dict:
    stops = [e for e in trace if e.get("type") == "stop_reason"]
    sel = [e for e in trace if e.get("type") == "categories_selected"]
    inj = [e for e in trace if e.get("type") == "memory_injected"]
    ded = [e for e in trace if e.get("type") == "dedupe"]
    stop = stops[-1] if stops else {}
    ranked_nodes, retrieved_sids = _ranked_retrieval_ids(engine_name, trace, retrieval_items)
    out = {
        "stop_reason": stop.get("reason"),
        "categories_selected": sel[-1].get("categories", []) if sel else [],
        "nodes": inj[-1].get("nodes", []) if inj else [],
        "ranked_nodes": ranked_nodes,
        "retrieved_session_ids": retrieved_sids,
        "suf_steps": sum(1 for e in trace if e.get("type") == "sufficiency"),
        "nbr_calls": sum(1 for e in trace if e.get("type") == "expand"),
        "shared_jumps": sum(1 for e in trace if e.get("type") == "shared_jump"),
        "dedupe_removed": ded[-1].get("removed_sentences", 0) if ded else 0,
    }
    if stop.get("fixed_k_exceeded_at_start"):
        out["fixed_k_exceeded_at_start"] = True
    return out


def _parse_ks(raw: str | None) -> tuple[int, ...]:
    if not raw:
        return DEFAULT_KS
    vals = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        k = int(part)
        if k <= 0:
            raise SystemExit(f"K values must be positive integers, got {k}")
        vals.append(k)
    return tuple(sorted(set(vals))) or DEFAULT_KS


def _chainrsum_overrides(args) -> dict:
    ov: dict = {}
    for arg_name, field_name in (
        ("gamma", "gamma"),
        ("K", "K"),
        ("anchors_per_chain", "anchors_per_chain"),
        ("include_newest", "include_newest"),
        ("fixed_k", "fixed_k"),
        ("t_max", "t_max"),
        ("grounded", "grounded_pm"),
        ("shared_link_sim", "shared_link_sim"),
        ("sel_fallback_sim", "sel_fallback_sim"),
        ("semantic_dedupe_sim", "semantic_dedupe_sim"),
        ("local_judge", "local_judge"),
        ("local_judge_conf", "local_judge_conf"),
    ):
        val = getattr(args, arg_name, None)
        if val is not None:
            ov[field_name] = val
    return ov


def _build_chainrsum_cfg(spec: str, overrides: dict) -> ChainRsumConfig | None:
    name, var = parse_engine_name(spec)
    if name != "chainrsum":
        return None
    base = get_variant(var)
    return replace(base, **overrides) if overrides else base


def summarize(rows: list[dict], mem_rows: list[dict] | None = None) -> dict:
    by_engine: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if "error" not in r:
            by_engine[r["engine"]].append(r)
    mem_by_engine: dict[str, list[dict]] = defaultdict(list)
    for m in mem_rows or []:
        mem_by_engine[m["engine"]].append(m)
    out = {}
    for eng, rs in sorted(by_engine.items()):
        m = score_pairs([r["prediction"] for r in rs], [r["reference"] for r in rs])
        n = len(rs)
        stops = Counter(
            r["trace_summary"]["stop_reason"]
            for r in rs
            if r.get("trace_summary", {}).get("stop_reason")
        )
        m.update({
            "dialogs": len({r["dialog_id"] for r in rs}),
            "avg_memory_tokens": sum(r["memory_tokens"] for r in rs) / n,
            "avg_llm_calls_per_reply": sum(r["usage"]["total_calls"] for r in rs) / n,
            "avg_prompt_tokens_per_reply": sum(r["usage"]["prompt_tokens"] for r in rs) / n,
            "avg_completion_tokens_per_reply": sum(
                r["usage"].get("completion_tokens", 0) for r in rs
            ) / n,
            "avg_latency_s_per_reply": sum(r["usage"].get("latency_s", 0.0) for r in rs) / n,
            "avg_embed_calls_per_reply": sum(r["usage"].get("embed_calls", 0) for r in rs) / n,
            "avg_suf_steps_per_reply": sum(
                r.get("trace_summary", {}).get("suf_steps", 0) for r in rs
            ) / n,
            "avg_nbr_calls_per_reply": sum(
                r.get("trace_summary", {}).get("nbr_calls", 0) for r in rs
            ) / n,
            "stop_reasons": dict(stops),
        })
        ms = mem_by_engine.get(eng, [])
        if ms:
            mn = len(ms)
            m["avg_write_calls_per_dialog"] = sum(
                x.get("write_usage", {}).get("total_calls", 0) for x in ms
            ) / mn
            m["avg_write_tokens_per_dialog"] = sum(
                x.get("write_usage", {}).get("prompt_tokens", 0)
                + x.get("write_usage", {}).get("completion_tokens", 0)
                for x in ms
            ) / mn
            m["avg_write_embed_calls_per_dialog"] = sum(
                x.get("write_usage", {}).get("embed_calls", 0) for x in ms
            ) / mn
        out[eng] = m
    return out


def print_summary(summary: dict) -> None:
    engines = summary.get("engines", summary)
    hdr = f"{'engine':<14}{'n':>5}{'err':>5}{'dlg':>5}{'F1':>8}{'BLEU-1':>8}{'BLEU-2':>8}{'mem tok':>9}{'calls':>7}{'pred w':>8}{'ref w':>7}"
    print(hdr + "\n" + "-" * len(hdr))
    fmt = lambda v, d=2: "N/A".rjust(8) if v is None else f"{v:8.{d}f}"  # noqa: E731
    for eng, m in engines.items():
        tok_s = "N/A".rjust(9) if m.get("avg_memory_tokens") is None else f"{m['avg_memory_tokens']:9.0f}"
        call_s = "N/A".rjust(7) if m.get("avg_llm_calls_per_reply") is None else f"{m['avg_llm_calls_per_reply']:7.2f}"
        print(f"{eng:<14}{m['n']:>5}{m.get('n_errors', 0):>5}{m['dialogs']:>5}"
              f"{fmt(m.get('f1'))}{fmt(m.get('bleu1'))}{fmt(m.get('bleu2'))}"
              f"{tok_s}{call_s}{fmt(m.get('avg_pred_words'), 1)}{fmt(m.get('avg_ref_words'), 1)}")


def _write_report(out: Path, *, dataset: str, annotations, ks, baseline: str,
                  n_boot: int, seed: int, meta: dict, compute_bertscore: bool = False,
                  quiet: bool = False, log=print) -> dict:
    pred_path = out / "predictions.jsonl"
    mem_path = out / "memories.jsonl"
    rows = _read_jsonl(pred_path)
    mem_rows = _read_jsonl(mem_path)
    j_path = out / "judge_summary.json"
    judge_summary = json.loads(j_path.read_text(encoding="utf-8")) if j_path.exists() else None
    report = evaluate_run(
        rows, mem_rows, dataset=dataset, annotations=annotations,
        ks=ks, baseline=baseline, n_boot=n_boot, seed=seed, meta=meta,
        compute_bertscore=compute_bertscore, judge_summary=judge_summary,
    )
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_markdown_report(report)
    (out / "report.md").write_text(md, encoding="utf-8")
    (out / "predictions.csv").write_text(predictions_csv(out), encoding="utf-8")
    if not quiet:
        print()
        print_summary(report)
        errors = sum(1 for r in rows if "error" in r)
        if errors:
            log(f"\n{errors} predictions failed with errors (see predictions.jsonl)")
    return report


def _write_progress(out: Path, **data) -> None:
    p = out / "progress.json"
    cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    cur.update(data, updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    p.write_text(json.dumps(cur, indent=2), encoding="utf-8")


def default_run_id(dataset: str, model: str, *, session: int = 5, n: int = 20, style: str = "paper") -> str:
    task = TASKS.get(dataset, "response")
    extra = f"-s{session}" if task == "response" else ""
    return f"{dataset}{extra}-n{n}-{style}-{model.replace('/', '_')}"


def rescore_run_dir(
    out: Path,
    *,
    annotations_path: str | Path | None = None,
    ks=DEFAULT_KS,
    baseline: str = "rsum",
    n_boot: int = 10_000,
    seed: int = 42,
    compute_bertscore: bool = False,
    quiet: bool = False,
) -> dict:
    """Recompute summary.json and report.md (merging judge_summary.json if present)."""
    cfg_path = out / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"config.json not found in {out}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dataset = cfg.get("dataset", "msc")
    if annotations_path:
        ann = load_annotations(annotations_path, expected_dataset=dataset)
    elif dataset == "locomo":
        ann = build_locomo_annotations(load_dataset(
            "locomo", session=cfg.get("session", 0), n=cfg.get("n"), categories=cfg.get("categories"),
        ))
    elif dataset == "probes":
        ann = build_probes_annotations(load_dataset(
            "probes", session=cfg.get("session", 0), n=cfg.get("n"),
            reviewed_only=bool(cfg.get("reviewed_only", False)), categories=cfg.get("categories"),
        ))
    else:
        ann = None
    return _write_report(
        out, dataset=dataset, annotations=ann, ks=ks, baseline=baseline,
        n_boot=n_boot, seed=seed, meta=cfg, compute_bertscore=compute_bertscore, quiet=quiet,
    )


def execute_run(
    *,
    dataset: str,
    engines: list[str],
    out: Path,
    llm,
    embedder=None,
    session: int = 5,
    n: int | None = 20,
    max_targets: int = 0,
    style: str = "paper",
    reviewed_only: bool = False,
    categories: list[str] | None = None,
    annotations=None,
    chunk_tokens: int | None = None,
    chainrsum_overrides: dict | None = None,
    ks=DEFAULT_KS,
    baseline: str = "rsum",
    n_boot: int = 10_000,
    seed: int = 42,
    compute_bertscore: bool = False,
    should_stop=None,
    log=print,
    quiet_summary: bool = False,
) -> dict:
    """Execute (or resume) a benchmark run into `out` and write summary/report/CSV."""
    s = get_settings()
    for e in engines:
        parse_engine_name(e)

    overrides = dict(chainrsum_overrides or {})
    chunk_tok = s.write_chunk_tokens if chunk_tokens is None else chunk_tokens
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"
    mem_path = out / "memories.jsonl"
    cfg_path = out / "config.json"
    task = TASKS.get(dataset, "response")

    if not cfg_path.exists():
        cfg_meta = {
            "run_id": out.name, "dataset": dataset, "task": task, "session": session, "n": n,
            "max_targets": max_targets, "engines": engines, "style": style,
            "reviewed_only": reviewed_only, "categories": categories,
            "provider": llm.provider, "model": llm.model,
            "reasoning_effort": s.llm_reasoning_effort, "temperature": 0.0,
            "embed_model": getattr(embedder, "model", None) if embedder else None,
            "chunk_tokens": chunk_tok,
            "chainrsum_overrides": overrides,
            "git_commit": _git_commit(),
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        cfg_path.write_text(json.dumps(cfg_meta, indent=2), encoding="utf-8")
    else:
        cfg_meta = json.loads(cfg_path.read_text(encoding="utf-8"))
        for k, now in (("dataset", dataset), ("model", llm.model), ("style", style)):
            if cfg_meta.get(k, "paper" if k == "style" else None) != now:
                raise ValueError(f"run {out.name} was made with {k}={cfg_meta.get(k)!r}, not {now!r}")

    done = {(r["engine"], r["dialog_id"], r["turn_idx"]) for r in _read_jsonl(pred_path)}
    mem_done = {(r["engine"], r["dialog_id"]) for r in _read_jsonl(mem_path)}
    samples = load_dataset(
        dataset, session=session, n=n,
        reviewed_only=reviewed_only, categories=categories,
    )
    if annotations is None and dataset == "locomo":
        annotations = build_locomo_annotations(samples)
    elif annotations is None and dataset == "probes":
        annotations = build_probes_annotations(samples)

    total = sum(len(x.targets()[:max_targets] if max_targets else x.targets()) for x in samples) * len(engines)
    _write_progress(out, status="running", total=total, done=len(done), error=None)
    log(f"run {out.name}: {len(samples)} {dataset} samples x {engines} | {llm.provider}/{llm.model} "
        f"| {len(done)}/{total} predictions done\n-> {out}")

    status = "done"
    err_msg = None
    t_start = time.time()
    try:
        for di, sample in enumerate(samples, 1):
            if should_stop and should_stop():
                status = "stopped"
                break
            targets = sample.targets()
            if max_targets:
                targets = targets[:max_targets]
            for eng_name in engines:
                if should_stop and should_stop():
                    status = "stopped"
                    break
                todo = [t for t in targets if (eng_name, sample.id, t.turn_idx) not in done]
                if not todo:
                    continue
                base_eng = parse_engine_name(eng_name)[0]
                is_cr = base_eng == "chainrsum"
                if is_cr:
                    kw = {"embedder": embedder, "run_id": out.name}
                    cfg_obj = _build_chainrsum_cfg(eng_name, overrides)
                    if cfg_obj is not None:
                        kw["cfg"] = cfg_obj
                elif base_eng == "flat_rag":
                    kw = {"embedder": embedder}
                else:
                    kw = {}
                engine = make_engine(eng_name, llm, style=style, **kw)
                use_chunks = eng_name != "context_only" and chunk_tok > 0
                try:
                    with metered() as wm:
                        for sess in sample.past_sessions:
                            if should_stop and should_stop():
                                raise InterruptedError("stopped")
                            parts = chunk_session(sess, chunk_tok) if use_chunks else [sess]
                            for part in parts:
                                engine.write(part, Trace())
                except InterruptedError:
                    status = "stopped"
                    break
                except LLMError as e:
                    if e.status == 429:
                        raise QuotaExhausted(str(e)) from None
                    log(f"  ! {sample.id} {eng_name}: write failed: {e}")
                    continue
                if (eng_name, sample.id) not in mem_done:
                    _append(mem_path, {
                        "engine": eng_name, "dialog_id": sample.id,
                        "state": engine.get_state(), "write_usage": wm.summary(),
                    })
                    mem_done.add((eng_name, sample.id))
                for t in todo:
                    if should_stop and should_stop():
                        status = "stopped"
                        break
                    try:
                        reply = engine.respond(t.context)
                    except LLMError as e:
                        if e.status == 429:
                            raise QuotaExhausted(str(e)) from None
                        _append(pred_path, {
                            "engine": eng_name, "dialog_id": sample.id,
                            "turn_idx": t.turn_idx, "error": str(e),
                        })
                        continue
                    qm = (sample.meta.get("qa_meta") or {}).get(t.turn_idx) or {}
                    row = {
                        "engine": eng_name, "dialog_id": sample.id, "turn_idx": t.turn_idx,
                        "query": t.context[-1].text, "reference": t.reference,
                        "prediction": reply.text, "memory_tokens": reply.retrieval.tokens,
                        "usage": reply.usage,
                        "trace_summary": _trace_summary(
                            reply.trace,
                            engine_name=eng_name,
                            retrieval_items=reply.retrieval.items,
                        ),
                    }
                    if qm:
                        row["qa_category"] = qm.get("category_name") or qm.get("category")
                        row["unanswerable"] = bool(qm.get("unanswerable", False))
                    _append(pred_path, row)
                    done.add((eng_name, sample.id, t.turn_idx))
                    _write_progress(out, done=len(done))
                if status == "stopped":
                    break
            if status == "stopped":
                break
            log(f"  [{di}/{len(samples)}] {sample.id} done "
                f"({len(done)}/{total}, {time.time() - t_start:.0f}s)")
    except QuotaExhausted as e:
        status, err_msg = "quota", str(e)
        log(f"\nStopped: provider quota/rate limit exhausted ({e}).\n"
            f"Resume later with --run-id {out.name}.")
    except KeyboardInterrupt:
        status = "stopped"
        log(f"\nInterrupted. Resume with --run-id {out.name}.")
    except Exception as e:
        status, err_msg = "error", f"{type(e).__name__}: {e}"
        raise
    finally:
        _write_progress(out, status=status, done=len(done), error=err_msg)

    return _write_report(
        out, dataset=dataset, annotations=annotations, ks=ks,
        baseline=baseline, n_boot=n_boot, seed=seed, meta=cfg_meta,
        compute_bertscore=compute_bertscore, quiet=quiet_summary, log=log,
    )


def run(args) -> int:
    ks = _parse_ks(args.ks)
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if getattr(args, "categories", None) else None
    reviewed_only = bool(getattr(args, "reviewed_only", False))
    use_bertscore = bool(getattr(args, "bertscore", False))
    if args.rescore:
        out = Path(args.rescore)
        try:
            rescore_run_dir(
                out, annotations_path=args.annotations, ks=ks, baseline=args.baseline,
                n_boot=args.bootstrap_samples, seed=args.seed, compute_bertscore=use_bertscore,
            )
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from None
        print(f"\nUpdated {out / 'summary.json'} and {out / 'report.md'}")
        return 0

    engines = args.engines.split(",")
    for e in engines:
        try:
            parse_engine_name(e)
        except ValueError as err:
            raise SystemExit(str(err)) from None

    if getattr(args, "estimate", False):
        samples = load_dataset(
            args.dataset, session=args.session, n=args.n,
            reviewed_only=reviewed_only, categories=cats,
        )
        print(format_estimate(estimate_cost(samples, engines, max_targets=args.max_targets)))
        return 0

    s = get_settings()
    set_quota_wait(args.quota_wait_hours * 3600)
    llm = make_llm(args.provider, args.model)
    ann = load_annotations(args.annotations, expected_dataset=args.dataset) if args.annotations else None
    needs_emb = any(parse_engine_name(e)[0] in ("chainrsum", "flat_rag") for e in engines)
    emb = make_embedder() if needs_emb else None
    overrides = _chainrsum_overrides(args)
    run_id = args.run_id or default_run_id(args.dataset, llm.model, session=args.session, n=args.n, style=args.style)
    out = s.data_dir / "runs" / run_id
    try:
        execute_run(
            dataset=args.dataset, engines=engines, out=out, llm=llm, embedder=emb,
            session=args.session, n=args.n, max_targets=args.max_targets,
            style=args.style, reviewed_only=reviewed_only, categories=cats,
            annotations=ann, chunk_tokens=args.chunk_tokens,
            chainrsum_overrides=overrides, ks=ks, baseline=args.baseline,
            n_boot=args.bootstrap_samples, seed=args.seed,
            compute_bertscore=use_bertscore,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="msc", choices=["msc", "carecall", "locomo", "probes"])
    ap.add_argument("--session", type=int, default=5,
                    help="eval session for MSC/CareCall; max sessions for LoCoMo (0 = all)")
    ap.add_argument("--n", type=int, default=20, help="number of dialogues")
    ap.add_argument("--max-targets", type=int, default=0, help="cap targets per dialogue (0 = all)")
    ap.add_argument("--reviewed-only", action="store_true",
                    help="for changing-facts probes: only include manually reviewed conversations")
    ap.add_argument("--categories", type=str, default=None,
                    help="comma-separated QA categories to include (e.g. current,previous)")
    ap.add_argument("--engines", default="rsum",
                    help="comma list: rsum, context_only, bm25:5, flat_rag, chainrsum, chainrsum:V4 ...")
    ap.add_argument("--style", default="paper", choices=["paper", "chat"],
                    help="paper = verbatim paper prompts; chat = add a short-reply system message")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--run-id")
    ap.add_argument("--quota-wait-hours", type=float, default=6.0,
                    help="max hours one request may wait for a daily quota to refill (0 = stop)")
    ap.add_argument("--chunk-tokens", type=int, default=None,
                    help="max session tokens per write chunk (default from settings; 0 disables)")
    # Optional ChainRsum hyperparameter overrides for fair ablations / sweeps.
    ap.add_argument("--gamma", type=float, default=None, help="override category-merge threshold γ")
    ap.add_argument("--K", type=int, default=None, help="override per-chain sentence cap K")
    ap.add_argument("--anchors-per-chain", type=int, default=None, help="override top-k anchors")
    ap.add_argument("--include-newest", action=argparse.BooleanOptionalAction, default=None,
                    help="include/exclude newest version in D2 starting context")
    ap.add_argument("--fixed-k", type=int, default=None, help="override V11 total node budget")
    ap.add_argument("--t-max", type=int, default=None, help="override max reflective loop steps")
    ap.add_argument("--grounded", action=argparse.BooleanOptionalAction, default=None,
                    help="enable/disable D3 P_m grounding instruction (for ablation)")
    ap.add_argument("--shared-link-sim", type=float, default=None,
                    help="override cosine threshold for cross-category shared_with linking")
    ap.add_argument("--sel-fallback-sim", type=float, default=None,
                    help="override P_sel cosine safety-net rescue threshold")
    ap.add_argument("--semantic-dedupe-sim", type=float, default=None,
                    help="override sentence cosine threshold for semantic deduplication")
    ap.add_argument("--local-judge", action=argparse.BooleanOptionalAction, default=None,
                    help="enable/disable distilled local judge routing (Review 3)")
    ap.add_argument("--local-judge-conf", type=float, default=None,
                    help="min confidence |2p-1| for local judge before LLM fallback")
    # Research-grade evaluation options (no extra LLM calls).
    ap.add_argument("--annotations", type=str, default=None,
                    help="path to ground-truth annotation JSON (retrieval/factual/hallucination/updates)")
    ap.add_argument("--ks", type=str, default="1,3,5,10",
                    help="comma-separated K values for Recall@K and NDCG@K (default: 1,3,5,10)")
    ap.add_argument("--baseline", type=str, default="rsum",
                    help="baseline engine name for paired statistical validation")
    ap.add_argument("--bootstrap-samples", type=int, default=10_000,
                    help="paired bootstrap resamples for 95%% CIs")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for bootstrap CIs")
    ap.add_argument("--bertscore", action="store_true",
                    help="compute optional BERTScore F1 (requires requirements-eval.txt)")
    ap.add_argument("--estimate", action="store_true",
                    help="print rough token/call cost estimate and exit without LLM calls")
    ap.add_argument("--rescore", type=str, default=None,
                    help="re-evaluate an existing data/runs/<run_id> folder without LLM calls")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
