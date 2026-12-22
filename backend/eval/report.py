"""Consolidated evaluation reporting, metric aggregation, and paired statistics.

Builds both structured JSON (`summary.json`) and a readable Markdown report
(`report.md`) covering:
  - Answer quality: Token F1, BLEU-1, BLEU-2
  - Retrieval quality: Recall@K, MRR, NDCG@K (configurable K, default 1,3,5,10)
  - Memory reliability: Factual Precision, Factual Recall, Factual F1
  - Answer reliability: Hallucination Rate (lower is better)
  - Memory updating: Knowledge Update Accuracy (with breakdown by update type)
  - Efficiency: Average Memory Tokens, LLM Calls/Reply, Prompt Tokens/Reply
  - Descriptive: Avg Prediction/Reference Words, Samples, Errors, Dialogues
  - Statistical validation: paired t-test + 95% t-CI + paired bootstrap 95% CI
    + Relative Improvement % (candidate vs. baseline, default `rsum`)
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
from typing import Mapping, Sequence

from .annotations import DATASET_CAPABILITIES, AnnotationBundle
from .metrics import (
    DEFAULT_KS,
    bertscore_f1,
    bleu,
    f1,
    factual_scores,
    hallucination_rate,
    knowledge_update_accuracy,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    score_pairs,
    score_qa_item,
    score_retrieval,
)
from .stats import paired_t_test


def _fmt_num(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_with_n(val: float | None, n: int | None, total_n: int, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    s = f"{val:.{decimals}f}{suffix}"
    if n is not None and n != total_n:
        return f"{s} (n={n})"
    return s


def _retrieval_ids_for_engine(row: dict, granularity: str) -> list[str] | None:
    """Return ranked IDs matching `granularity`, or None if the engine lacks it."""
    eng = str(row.get("engine", ""))
    ts = row.get("trace_summary") or {}
    if eng.startswith("rsum"):
        return None
    if granularity == "node":
        if not eng.startswith("chainrsum"):
            return None
        return list(ts.get("ranked_nodes") if "ranked_nodes" in ts else ts.get("nodes", []))
    if granularity == "session":
        if "retrieved_session_ids" in ts:
            return list(ts["retrieved_session_ids"])
        return None
    return None


def _per_sample_metric_maps(
    rows_by_engine: Mapping[str, list[dict]],
    *,
    annotations: AnnotationBundle | None,
    ks: Sequence[int],
    dataset: str = "unknown",
    compute_bertscore: bool = False,
) -> tuple[dict[str, dict[str, dict]], dict[str, dict]]:
    """Compute per-engine aggregated metrics AND aligned per-sample maps for stats."""
    ret_map = annotations.retrieval_map() if annotations else {}
    fact_map = annotations.factual_map() if annotations else {}
    hal_map = annotations.hallucination_map() if annotations else {}
    upd_map = annotations.update_map() if annotations else {}

    ks_clean = tuple(sorted({int(k) for k in ks if int(k) > 0}))
    sample_scores: dict[str, dict[str, dict]] = {}
    aggregates: dict[str, dict] = {}

    for eng, rs in sorted(rows_by_engine.items()):
        ok_rows = [r for r in rs if "error" not in r]
        err_rows = [r for r in rs if "error" in r]
        sm: dict[str, dict] = {
            "f1": {}, "bleu1": {}, "bleu2": {},
            "qa_contains": {}, "qa_em": {}, "bertscore_f1": {},
            "memory_tokens": {}, "llm_calls": {}, "prompt_tokens": {},
            "mrr": {}, "hallucination_rate": {},
            "factual_precision": {}, "factual_recall": {}, "factual_f1": {},
            "knowledge_update_accuracy": {},
        }
        for k in ks_clean:
            sm[f"recall@{k}"] = {}
            sm[f"ndcg@{k}"] = {}

        # Answer quality (exclude rows where reference is explicitly None).
        aq_pairs = score_pairs(
            [r.get("prediction") for r in ok_rows],
            [r.get("reference") for r in ok_rows],
        )
        qa_rows = [
            r for r in ok_rows
            if r.get("reference") is not None
            and ("qa_category" in r or "unanswerable" in r or dataset in ("probes", "locomo"))
        ]
        qa_agg = None
        if qa_rows:
            by_cat: dict[str, list[dict]] = defaultdict(list)
            all_q: list[dict] = []
            for r in qa_rows:
                key = (r["dialog_id"], r["turn_idx"])
                pred = "" if r.get("prediction") is None else r["prediction"]
                ref = r["reference"]
                unans = bool(r.get("unanswerable", False))
                sc = score_qa_item(pred, ref, unanswerable=unans)
                sm["qa_contains"][key] = 100.0 * sc["contains"]
                sm["qa_em"][key] = 100.0 * sc["em"]
                all_q.append(sc)
                cat_lbl = str(r.get("qa_category") or ("unanswerable" if unans else "answerable"))
                by_cat[cat_lbl].append(sc)
            qn = len(all_q)
            qa_agg = {
                "n": qn,
                "contains": 100.0 * sum(x["contains"] for x in all_q) / qn,
                "em": 100.0 * sum(x["em"] for x in all_q) / qn,
                "f1": 100.0 * sum(x["f1"] for x in all_q) / qn,
                "abstained": 100.0 * sum(x["abstained"] for x in all_q) / qn,
                "by_category": {
                    cat: {
                        "n": len(items),
                        "contains": 100.0 * sum(x["contains"] for x in items) / len(items),
                        "em": 100.0 * sum(x["em"] for x in items) / len(items),
                        "f1": 100.0 * sum(x["f1"] for x in items) / len(items),
                        "abstained": 100.0 * sum(x["abstained"] for x in items) / len(items),
                    }
                    for cat, items in sorted(by_cat.items())
                },
            }

        bs_mean = None
        if compute_bertscore:
            valid_bs = [
                (r, "" if r.get("prediction") is None else r["prediction"], r["reference"])
                for r in ok_rows if r.get("reference") is not None
            ]
            if valid_bs:
                bs_scores = bertscore_f1([p for _, p, _ in valid_bs], [rf for _, _, rf in valid_bs])
                for (r, _, _), val in zip(valid_bs, bs_scores):
                    sm["bertscore_f1"][(r["dialog_id"], r["turn_idx"])] = val
                bs_mean = sum(bs_scores) / len(bs_scores)
        for r in ok_rows:
            key = (r["dialog_id"], r["turn_idx"])
            ref = r.get("reference")
            pred = "" if r.get("prediction") is None else r.get("prediction")
            if ref is not None:
                sm["f1"][key] = 100.0 * f1(pred, ref)
                sm["bleu1"][key] = 100.0 * bleu(pred, ref, 1)
                sm["bleu2"][key] = 100.0 * bleu(pred, ref, 2)
            sm["memory_tokens"][key] = float(r.get("memory_tokens", 0))
            usage = r.get("usage") or {}
            sm["llm_calls"][key] = float(usage.get("total_calls", 0))
            sm["prompt_tokens"][key] = float(usage.get("prompt_tokens", 0))

        # Retrieval metrics (only on engines matching annotation granularity).
        ret_ranked: list[list[str]] = []
        ret_rels: list[dict | list] = []
        ret_na_reason: str | None = None
        if not ret_map:
            ret_na_reason = "no retrieval relevance annotations supplied"
        else:
            seen_gran = set()
            for r in ok_rows:
                key = (r["dialog_id"], r["turn_idx"])
                ann = ret_map.get(key)
                if ann is None:
                    continue
                seen_gran.add(ann.granularity)
                ids = _retrieval_ids_for_engine(r, ann.granularity)
                if ids is None:
                    continue
                ret_ranked.append(ids)
                ret_rels.append(ann.relevant)
                rr = reciprocal_rank(ids, ann.relevant)
                if rr is not None:
                    sm["mrr"][key] = rr
                for k in ks_clean:
                    rv = recall_at_k(ids, ann.relevant, k)
                    if rv is not None:
                        sm[f"recall@{k}"][key] = rv
                    nv = ndcg_at_k(ids, ann.relevant, k)
                    if nv is not None:
                        sm[f"ndcg@{k}"][key] = nv
            if not ret_ranked:
                if eng.startswith("rsum"):
                    ret_na_reason = "rsum injects one global summary (no ranked retrieval step)"
                elif seen_gran == {"node"} and not eng.startswith("chainrsum"):
                    ret_na_reason = "engine does not retrieve at node granularity"
                else:
                    ret_na_reason = "no matching retrieval annotations for this engine's samples"
        ret_agg = score_retrieval(ret_ranked, ret_rels, ks=ks_clean) if ret_ranked else {
            "n": 0, "mrr": None,
            "recall_at_k": {str(k): None for k in ks_clean},
            "ndcg_at_k": {str(k): None for k in ks_clean},
        }
        ret_agg["na_reason"] = ret_na_reason

        # Factual reliability (per-dialogue verdicts against final stored memory).
        fp_vals: list[float] = []
        fr_vals: list[float] = []
        ff_vals: list[float] = []
        dlg_ids = sorted({r["dialog_id"] for r in ok_rows} | {d for (e, d) in fact_map if e == eng})
        for did in dlg_ids:
            ann = fact_map.get((eng, did))
            if ann is None:
                continue
            sc = factual_scores(
                [v.model_dump() for v in ann.stored_facts],
                [g.model_dump() for g in ann.gold_facts],
            )
            if sc["precision"] is not None:
                fp_vals.append(sc["precision"])
                sm["factual_precision"][did] = sc["precision"]
            if sc["recall"] is not None:
                fr_vals.append(sc["recall"])
                sm["factual_recall"][did] = sc["recall"]
            if sc["f1"] is not None:
                ff_vals.append(sc["f1"])
                sm["factual_f1"][did] = sc["f1"]
        fact_agg = {
            "n": len(ff_vals),
            "n_precision": len(fp_vals),
            "n_recall": len(fr_vals),
            "precision": (sum(fp_vals) / len(fp_vals)) if fp_vals else None,
            "recall": (sum(fr_vals) / len(fr_vals)) if fr_vals else None,
            "f1": (sum(ff_vals) / len(ff_vals)) if ff_vals else None,
            "na_reason": None if (fp_vals or fr_vals or ff_vals) else "no factual annotations supplied",
        }

        # Hallucination rate (per-reply claim verdicts; supported by memory OR conversation).
        hal_unsupported = 0
        hal_total_claims = 0
        hal_rates: list[float] = []
        for r in ok_rows:
            key = (r["dialog_id"], r["turn_idx"])
            ann = hal_map.get((eng, r["dialog_id"], r["turn_idx"]))
            if ann is None:
                continue
            sc = hallucination_rate([c.model_dump() for c in ann.claims])
            if sc["rate"] is not None:
                hal_rates.append(sc["rate"])
                hal_unsupported += sc["unsupported"]
                hal_total_claims += sc["total_claims"]
                sm["hallucination_rate"][key] = sc["rate"]
        hal_agg = {
            "n": len(hal_rates),
            "unsupported_claims": hal_unsupported,
            "total_claims": hal_total_claims,
            # Macro mean over annotated replies (used for paired t-test) + micro rate.
            "rate": (sum(hal_rates) / len(hal_rates)) if hal_rates else None,
            "micro_rate": (100.0 * hal_unsupported / hal_total_claims) if hal_total_claims > 0 else None,
            "na_reason": None if hal_rates else "no hallucination claim annotations supplied",
        }

        # Knowledge Update Accuracy (per-dialogue latest-state update verdicts).
        upd_accs: list[float] = []
        upd_all_items: list[dict] = []
        upd_dlgs = sorted({r["dialog_id"] for r in ok_rows} | {d for (e, d) in upd_map if e == eng})
        for did in upd_dlgs:
            ann = upd_map.get((eng, did))
            if ann is None:
                continue
            items = [u.model_dump() for u in ann.updates]
            sc = knowledge_update_accuracy(items)
            if sc["accuracy"] is not None:
                upd_accs.append(sc["accuracy"])
                upd_all_items.extend(items)
                sm["knowledge_update_accuracy"][did] = sc["accuracy"]
        upd_micro = knowledge_update_accuracy(upd_all_items) if upd_all_items else {
            "correct": 0, "total": 0, "accuracy": None, "by_type": {},
        }
        upd_agg = {
            "n": len(upd_accs),
            "correct": upd_micro["correct"],
            "total_updates": upd_micro["total"],
            "accuracy": (sum(upd_accs) / len(upd_accs)) if upd_accs else None,
            "micro_accuracy": upd_micro["accuracy"],
            "by_type": upd_micro["by_type"],
            "na_reason": None if upd_accs else "no knowledge-update annotations supplied",
        }

        n_ok = len(ok_rows)
        stops = Counter(
            r["trace_summary"]["stop_reason"]
            for r in ok_rows
            if r.get("trace_summary", {}).get("stop_reason")
        )
        sample_scores[eng] = sm
        aggregates[eng] = {
            "n": n_ok,
            "n_errors": len(err_rows),
            "n_total": len(rs),
            "n_answer_quality": aq_pairs.get("n", 0),
            "dialogs": len({r["dialog_id"] for r in ok_rows}),
            "f1": aq_pairs.get("f1"),
            "bleu1": aq_pairs.get("bleu1"),
            "bleu2": aq_pairs.get("bleu2"),
            "qa": qa_agg,
            "bertscore_f1": bs_mean,
            "avg_pred_words": aq_pairs.get("avg_pred_words"),
            "avg_ref_words": aq_pairs.get("avg_ref_words"),
            "retrieval": ret_agg,
            "factual": fact_agg,
            "hallucination": hal_agg,
            "knowledge_updates": upd_agg,
            "avg_memory_tokens": (sum(r["memory_tokens"] for r in ok_rows) / n_ok) if n_ok else None,
            "avg_llm_calls_per_reply": (
                sum((r.get("usage") or {}).get("total_calls", 0) for r in ok_rows) / n_ok
            ) if n_ok else None,
            "avg_prompt_tokens_per_reply": (
                sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in ok_rows) / n_ok
            ) if n_ok else None,
            "avg_completion_tokens_per_reply": (
                sum((r.get("usage") or {}).get("completion_tokens", 0) for r in ok_rows) / n_ok
            ) if n_ok else None,
            "avg_latency_s_per_reply": (
                sum((r.get("usage") or {}).get("latency_s", 0.0) for r in ok_rows) / n_ok
            ) if n_ok else None,
            "avg_embed_calls_per_reply": (
                sum((r.get("usage") or {}).get("embed_calls", 0) for r in ok_rows) / n_ok
            ) if n_ok else None,
            "avg_suf_steps_per_reply": (
                sum((r.get("trace_summary") or {}).get("suf_steps", 0) for r in ok_rows) / n_ok
            ) if n_ok else None,
            "avg_nbr_calls_per_reply": (
                sum((r.get("trace_summary") or {}).get("nbr_calls", 0) for r in ok_rows) / n_ok
            ) if n_ok else None,
            "stop_reasons": dict(stops),
        }

    return sample_scores, aggregates


def compute_stats_vs_baseline(
    sample_scores: Mapping[str, Mapping[str, dict]],
    *,
    baseline: str = "rsum",
    ks: Sequence[int] = DEFAULT_KS,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict:
    """Paired statistical tests (t-test + t-CI + bootstrap CI + RI%) vs. `baseline`."""
    if baseline not in sample_scores:
        return {"baseline": baseline, "status": "baseline_missing", "comparisons": {}}
    ks_clean = tuple(sorted({int(k) for k in ks if int(k) > 0}))
    metric_specs: list[tuple[str, bool]] = [
        ("f1", False),
        ("bleu1", False),
        ("bleu2", False),
        ("qa_contains", False),
        ("qa_em", False),
        ("bertscore_f1", False),
        *((f"recall@{k}", False) for k in ks_clean),
        ("mrr", False),
        *((f"ndcg@{k}", False) for k in ks_clean),
        ("factual_precision", False),
        ("factual_recall", False),
        ("factual_f1", False),
        ("hallucination_rate", True),
        ("knowledge_update_accuracy", False),
        ("memory_tokens", True),
        ("llm_calls", True),
        ("prompt_tokens", True),
    ]
    base_maps = sample_scores[baseline]
    comparisons: dict[str, dict] = {}
    for eng in sorted(sample_scores):
        if eng == baseline:
            continue
        eng_maps = sample_scores[eng]
        per_metric: dict[str, dict] = {}
        for metric_name, lower_is_better in metric_specs:
            b_map = base_maps.get(metric_name, {})
            e_map = eng_maps.get(metric_name, {})
            common = sorted(set(b_map) & set(e_map))
            if not common:
                continue
            cand_vals = [e_map[k] for k in common]
            base_vals = [b_map[k] for k in common]
            per_metric[metric_name] = paired_t_test(
                cand_vals,
                base_vals,
                alpha=alpha,
                lower_is_better=lower_is_better,
                n_boot=n_boot,
                seed=seed,
            )
        comparisons[eng] = per_metric
    return {"baseline": baseline, "alpha": alpha, "n_boot": n_boot, "seed": seed,
            "status": "ok", "comparisons": comparisons}


def evaluate_run(
    rows: list[dict],
    mem_rows: list[dict] | None = None,
    *,
    dataset: str = "unknown",
    annotations: AnnotationBundle | None = None,
    ks: Sequence[int] = DEFAULT_KS,
    baseline: str = "rsum",
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 42,
    meta: dict | None = None,
    compute_bertscore: bool = False,
    judge_summary: dict | None = None,
) -> dict:
    """Produce a complete research-grade evaluation report dict."""
    ks_clean = tuple(sorted({int(k) for k in ks if int(k) > 0}))
    rows_by_engine: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        rows_by_engine[r["engine"]].append(r)

    mem_by_engine: dict[str, list[dict]] = defaultdict(list)
    for m in mem_rows or []:
        mem_by_engine[m["engine"]].append(m)

    sample_scores, engines = _per_sample_metric_maps(
        rows_by_engine, annotations=annotations, ks=ks_clean,
        dataset=dataset, compute_bertscore=compute_bertscore,
    )
    for eng, ms in mem_by_engine.items():
        if eng not in engines or not ms:
            continue
        mn = len(ms)
        engines[eng]["avg_write_calls_per_dialog"] = sum(
            (x.get("write_usage") or {}).get("total_calls", 0) for x in ms
        ) / mn
        engines[eng]["avg_write_tokens_per_dialog"] = sum(
            (x.get("write_usage") or {}).get("prompt_tokens", 0)
            + (x.get("write_usage") or {}).get("completion_tokens", 0)
            for x in ms
        ) / mn
        engines[eng]["avg_write_embed_calls_per_dialog"] = sum(
            (x.get("write_usage") or {}).get("embed_calls", 0) for x in ms
        ) / mn

    stats = compute_stats_vs_baseline(
        sample_scores, baseline=baseline, ks=ks_clean, alpha=alpha, n_boot=n_boot, seed=seed,
    )
    ds_cap = DATASET_CAPABILITIES.get(dataset.lower(), {
        "native_answer_quality": True,
        "native_efficiency": True,
        "native_retrieval_relevance": False,
        "native_factual_verdicts": False,
        "native_hallucination_claims": False,
        "native_knowledge_updates": False,
        "notes": "Custom or unrecognized dataset.",
    })
    out_report = {
        "task": (meta or {}).get("task") or ("qa" if dataset in ("probes", "locomo") else "response"),
        "meta": {
            "dataset": dataset,
            "ks": list(ks_clean),
            "baseline": baseline,
            "annotations_provided": annotations is not None,
            **(meta or {}),
        },
        "dataset_capabilities": ds_cap,
        "engines": engines,
        "stats_vs_baseline": stats,
    }
    if judge_summary:
        out_report["judge"] = judge_summary
    return out_report


def render_markdown_report(report: dict) -> str:
    """Render consolidated Markdown comparison table + statistical validation table."""
    meta = report.get("meta") or {}
    engines = report.get("engines") or {}
    ks = meta.get("ks") or list(DEFAULT_KS)
    eng_names = sorted(engines)

    lines = [
        f"# ChainRsum Evaluation Report — `{meta.get('dataset', 'unknown')}`",
        "",
        f"- **Model:** `{meta.get('provider', '?')}/{meta.get('model', '?')}` | "
        f"**Style:** `{meta.get('style', '?')}` | **Git:** `{meta.get('git_commit', '?')}`",
        f"- **Annotations supplied:** `{meta.get('annotations_provided', False)}` | "
        f"**K values:** `{ks}` | **Baseline:** `{meta.get('baseline', 'rsum')}`",
        f"- **Overrides:** `{meta.get('chainrsum_overrides') or {}}`",
        "",
        "## Consolidated Comparison Table",
        "",
    ]
    if not eng_names:
        lines.append("_No evaluated engines found._")
        return "\n".join(lines) + "\n"

    header = "| Category | Metric | " + " | ".join(eng_names) + " |"
    sep = "|---|---|" + "|".join("---:" for _ in eng_names) + "|"
    lines += [header, sep]

    def add_row(category: str, label: str, getter):
        vals = [getter(engines[e]) for e in eng_names]
        lines.append(f"| {category} | {label} | " + " | ".join(vals) + " |")

    add_row("Answer quality", "Token F1 (↑)", lambda m: _fmt_with_n(m["f1"], m["n_answer_quality"], m["n"]))
    add_row("Answer quality", "BLEU-1 (↑)", lambda m: _fmt_with_n(m["bleu1"], m["n_answer_quality"], m["n"]))
    add_row("Answer quality", "BLEU-2 (↑)", lambda m: _fmt_with_n(m["bleu2"], m["n_answer_quality"], m["n"]))
    if any(engines[e].get("qa") for e in eng_names):
        add_row("Answer quality", "QA Contains (↑)", lambda m: _fmt_num((m.get("qa") or {}).get("contains"), suffix="%"))
        add_row("Answer quality", "QA Exact Match (↑)", lambda m: _fmt_num((m.get("qa") or {}).get("em"), suffix="%"))
    if any(engines[e].get("bertscore_f1") is not None for e in eng_names):
        add_row("Answer quality", "BERTScore F1 (↑)", lambda m: _fmt_num(m.get("bertscore_f1")))

    for k in ks:
        add_row(
            "Retrieval quality", f"Recall@{k} (↑)",
            lambda m, kk=k: _fmt_with_n(
                m["retrieval"]["recall_at_k"].get(str(kk)), m["retrieval"]["n"], m["n"], decimals=3,
            ),
        )
    add_row(
        "Retrieval quality", "MRR (↑)",
        lambda m: _fmt_with_n(m["retrieval"]["mrr"], m["retrieval"]["n"], m["n"], decimals=3),
    )
    for k in ks:
        add_row(
            "Retrieval quality", f"NDCG@{k} (↑)",
            lambda m, kk=k: _fmt_with_n(
                m["retrieval"]["ndcg_at_k"].get(str(kk)), m["retrieval"]["n"], m["n"], decimals=3,
            ),
        )

    add_row(
        "Memory reliability", "Factual Precision (↑)",
        lambda m: _fmt_with_n(m["factual"]["precision"], m["factual"]["n_precision"], m["dialogs"], suffix="%"),
    )
    add_row(
        "Memory reliability", "Factual Recall (↑)",
        lambda m: _fmt_with_n(m["factual"]["recall"], m["factual"]["n_recall"], m["dialogs"], suffix="%"),
    )
    add_row(
        "Memory reliability", "Factual F1 (↑)",
        lambda m: _fmt_with_n(m["factual"]["f1"], m["factual"]["n"], m["dialogs"], suffix="%"),
    )
    add_row(
        "Answer reliability", "Hallucination Rate (↓)",
        lambda m: _fmt_with_n(m["hallucination"]["rate"], m["hallucination"]["n"], m["n"], suffix="%"),
    )
    add_row(
        "Memory updating", "Knowledge Update Acc (↑)",
        lambda m: _fmt_with_n(
            m["knowledge_updates"]["accuracy"], m["knowledge_updates"]["n"], m["dialogs"], suffix="%",
        ),
    )

    add_row("Efficiency", "Avg Memory Tokens (↓)", lambda m: _fmt_num(m["avg_memory_tokens"], 1))
    add_row("Efficiency", "Avg LLM Calls / Reply (↓)", lambda m: _fmt_num(m["avg_llm_calls_per_reply"], 2))
    add_row("Efficiency", "Avg Prompt Tokens / Reply (↓)", lambda m: _fmt_num(m["avg_prompt_tokens_per_reply"], 1))

    add_row("Descriptive", "Avg Prediction Words", lambda m: _fmt_num(m["avg_pred_words"], 1))
    add_row("Descriptive", "Avg Reference Words", lambda m: _fmt_num(m["avg_ref_words"], 1))
    add_row("Descriptive", "Evaluated Samples", lambda m: str(m["n"]))
    add_row("Descriptive", "Failed Samples (Errors)", lambda m: str(m["n_errors"]))
    add_row("Descriptive", "Unique Dialogues", lambda m: str(m["dialogs"]))

    # Paired statistical validation section.
    stats = report.get("stats_vs_baseline") or {}
    comps = stats.get("comparisons") or {}
    lines += ["", f"## Statistical Comparison vs. `{stats.get('baseline', 'rsum')}`", ""]
    if stats.get("status") != "ok" or not any(comps.values()):
        lines.append("_No paired comparisons available (baseline missing or no overlapping samples)._")
    else:
        lines += [
            "| Engine | Metric | n | Base | Cand | Diff | RI% | 95% t-CI | 95% Boot CI | t | p | Dir | Sig@0.05 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for eng, per_m in comps.items():
            for metric_name, res in per_m.items():
                ci_t = (
                    f"[{res['ci_95_t'][0]:.3f}, {res['ci_95_t'][1]:.3f}]"
                    if res.get("ci_95_t") is not None else "N/A"
                )
                ci_b = (
                    f"[{res['ci_95_bootstrap'][0]:.3f}, {res['ci_95_bootstrap'][1]:.3f}]"
                    if res.get("ci_95_bootstrap") is not None else "N/A"
                )
                sig = "N/A" if res.get("significant") is None else ("yes" if res["significant"] else "no")
                lines.append(
                    f"| {eng} | {metric_name} | {res['n']} | "
                    f"{_fmt_num(res.get('baseline_mean'), 3)} | "
                    f"{_fmt_num(res.get('candidate_mean'), 3)} | "
                    f"{_fmt_num(res.get('mean_diff'), 3)} | "
                    f"{_fmt_num(res.get('relative_improvement_pct'), 2, '%')} | "
                    f"{ci_t} | {ci_b} | "
                    f"{_fmt_num(res.get('t_stat'), 3)} | "
                    f"{_fmt_num(res.get('p_value'), 4)} | "
                    f"{res.get('direction', 'N/A')} | {sig} |"
                )

    # Note unavailable metrics explicitly.
    na_notes = []
    for eng in eng_names:
        m = engines[eng]
        for sec, label in (
            ("retrieval", "Retrieval"),
            ("factual", "Factual"),
            ("hallucination", "Hallucination"),
            ("knowledge_updates", "Knowledge Update"),
        ):
            reason = m[sec].get("na_reason")
            if reason:
                na_notes.append(f"- `{eng}` {label}: `N/A` — {reason}")
    if na_notes:
        lines += ["", "## Unavailable Metrics (Missing Ground Truth / Not Applicable)", "", *na_notes]

    if any(engines[e].get("qa") and engines[e]["qa"].get("by_category") for e in eng_names):
        lines += [
            "",
            "## QA Breakdown by Question Category",
            "",
            "| Engine | Category | n | Contains (%) | EM (%) | Token F1 | Abstained (%) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for eng in eng_names:
            qa = engines[eng].get("qa") or {}
            for cat, stats_c in (qa.get("by_category") or {}).items():
                lines.append(
                    f"| {eng} | {cat} | {stats_c['n']} | "
                    f"{_fmt_num(stats_c.get('contains'))} | {_fmt_num(stats_c.get('em'))} | "
                    f"{_fmt_num(stats_c.get('f1'))} | {_fmt_num(stats_c.get('abstained'))} |"
                )

    judge = report.get("judge") or {}
    if judge:
        lines += ["", "## LLM Judge Summary (Estimated, Separate From Ground-Truth Labels)", ""]
        for e, v in (judge.get("single") or {}).items():
            lines.append(f"- Single `{e}`: **{v['mean']}**/100 (95% CI {v['lo']}-{v['hi']}, n={v['n']})")
        for k, v in (judge.get("pairwise") or {}).items():
            lines.append(f"- Pairwise `{k}`: A={v['a']} / B={v['b']} / tie={v['tie']} (A win={v['a_win_rate']})")
        for e, v in (judge.get("qa") or {}).items():
            lines.append(f"- QA Judge `{e}`: **{v['accuracy']}%** ({v.get('by_category')})")
        if "qa_premature_stop_rate" in judge:
            lines.append(f"- Premature-stop rate (suf=yes, wrong): **{judge['qa_premature_stop_rate']}%**")
        for e, v in (judge.get("audit") or {}).items():
            lines.append(
                f"- Memory Audit `{e}`: fabricated={v['fabricated_pct']}%, "
                f"incorrect={v['incorrect_pct']}%, missing/mem={v['missing_per_memory']}"
            )

    return "\n".join(lines) + "\n"


def predictions_csv(out: Path) -> str:
    """Export predictions.jsonl (plus attached single/qa judge columns if present) as CSV."""
    def _read_j(p: Path) -> list[dict]:
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    single = {
        (r["engine"], r["dialog_id"], str(r["item_id"])): r.get("score")
        for r in _read_j(out / "judge_single.jsonl")
    }
    qa = {
        (r["engine"], r["dialog_id"], str(r["item_id"])): r.get("correct")
        for r in _read_j(out / "judge_qa.jsonl")
    }
    buf = io.StringIO()
    cols = [
        "engine", "dialog_id", "turn_idx", "qa_category", "stop_reason",
        "query", "reference", "prediction", "memory_tokens",
        "judge_single", "judge_qa", "error",
    ]
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in _read_j(out / "predictions.jsonl"):
        item_id = str(r.get("item_id", r.get("turn_idx", "")))
        key = (r["engine"], r["dialog_id"], item_id)
        ts = r.get("trace_summary") or {}
        w.writerow({
            "engine": r.get("engine", ""),
            "dialog_id": r.get("dialog_id", ""),
            "turn_idx": r.get("turn_idx", ""),
            "qa_category": r.get("qa_category", r.get("category", "")),
            "stop_reason": r.get("stop_reason", ts.get("stop_reason", "")),
            "query": r.get("query", r.get("question", "")),
            "reference": r.get("reference", ""),
            "prediction": r.get("prediction", ""),
            "memory_tokens": r.get("memory_tokens", ""),
            "judge_single": single.get(key, ""),
            "judge_qa": qa.get(key, ""),
            "error": r.get("error", ""),
        })
    return buf.getvalue()

