"""Comprehensive tests for research-grade evaluation metrics, annotations, stats, and reporting."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

from eval.annotations import load_annotations
from eval.metrics import (
    bleu,
    f1,
    factual_scores,
    factual_scores_exact_claims,
    hallucination_rate,
    knowledge_update_accuracy,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    score_pairs,
    score_retrieval,
)
from eval.report import evaluate_run, render_markdown_report
from eval.runner import _ranked_retrieval_ids, _trace_summary, run
from eval.stats import (
    paired_bootstrap_ci,
    paired_t_test,
    student_t_critical,
    student_t_two_sided_pvalue,
)


# -------------------------------------------- 1. existing answer quality
def test_token_f1_and_bleu_edge_cases():
    assert f1("", "") == 1.0
    assert f1("", "hello") == 0.0
    assert f1("the a an", "") == 1.0  # both empty after normalization
    assert f1("cat cat", "cat") == pytest.approx(2 * 0.5 * 1.0 / 1.5)

    assert bleu("", "hello", 1) == 0.0
    assert bleu("hello", "", 2) == 0.0
    assert bleu("yes", "yes please", 2) > 0.0  # preserved 1-token BLEU-2 smoothing
    assert bleu("cat dog", "cat dog", 2) == pytest.approx(1.0)

    # Missing ref=None must be excluded (never scored as 0); None pred with ref counts as empty.
    sc = score_pairs(["hello", None, "ignored"], ["hello", "world", None])
    assert sc["n"] == 2
    assert sc["f1"] == pytest.approx(50.0)
    assert score_pairs(["a"], [None]) == {"n": 0}


# ---------------------------------------------------- 2. retrieval quality
def test_recall_at_k_binary_graded_and_edge_cases():
    ret = ["A", "A", "B", "C", "D"]  # duplicate A must not inflate recall
    rel = {"A": 2.0, "C": 1.0, "Z": 0.0}  # Z has grade 0 -> not relevant
    assert recall_at_k(ret, rel, 1) == pytest.approx(0.5)
    assert recall_at_k(ret, rel, 2) == pytest.approx(0.5)  # deduped top-2 = [A, B]
    assert recall_at_k(ret, rel, 3) == pytest.approx(1.0)  # deduped top-3 = [A, B, C]
    assert recall_at_k(ret, ["X"], 5) == 0.0
    assert recall_at_k(ret, [], 3) is None
    assert recall_at_k(ret, {"A": 0.0}, 3) is None
    with pytest.raises(ValueError):
        recall_at_k(ret, ["A"], 0)


def test_reciprocal_rank_and_dedupe():
    assert reciprocal_rank(["X", "A", "A"], ["A"]) == pytest.approx(0.5)
    assert reciprocal_rank(["A", "B"], ["B"]) == pytest.approx(0.5)
    assert reciprocal_rank(["X", "Y"], ["A"]) == 0.0
    assert reciprocal_rank(["A"], []) is None


def test_ndcg_at_k_graded_and_binary():
    # Ideal order for {A:3, B:1}: [A, B] -> IDCG = 7/log2(2) + 1/log2(3)
    idcg = 7.0 / math.log2(2) + 1.0 / math.log2(3)
    # Reversed [B, A]: DCG = 1/log2(2) + 7/log2(3)
    dcg_rev = 1.0 / math.log2(2) + 7.0 / math.log2(3)
    assert ndcg_at_k(["A", "B"], {"A": 3.0, "B": 1.0}, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["B", "A"], {"A": 3.0, "B": 1.0}, 2) == pytest.approx(dcg_rev / idcg)
    assert ndcg_at_k(["X", "Y"], {"A": 2.0}, 2) == 0.0
    assert ndcg_at_k(["A"], {}, 2) is None
    assert ndcg_at_k(["A", "B"], ["B"], 2) == pytest.approx((1.0 / math.log2(3)) / 1.0)
    with pytest.raises(ValueError):
        ndcg_at_k(["A"], {"A": -1.0}, 1)


def test_score_retrieval_aggregation():
    res = score_retrieval(
        [["A", "B"], ["X", "Y", "C"], ["Z"]],
        [["A"], ["C"], []],  # third query has no ground truth -> excluded
        ks=(1, 3, 5, 10),
    )
    assert res["n"] == 2
    assert res["mrr"] == pytest.approx((1.0 + 1.0 / 3.0) / 2.0)
    assert res["recall_at_k"]["1"] == pytest.approx(0.5)
    assert res["recall_at_k"]["3"] == pytest.approx(1.0)
    assert res["recall_at_k"]["10"] == pytest.approx(1.0)


# ---------------------------------------------- 3. factual reliability F1
def test_factual_scores_prevents_double_counting_and_handles_zeros():
    stored = [
        {"fact": "Works at NorthBank", "correct": True, "gold_id": "g1"},
        {"fact": "Employed by NorthBank", "correct": True, "gold_id": "g1"},  # duplicate gold_id
        {"fact": "Supervises a team", "correct": False, "gold_id": None},    # fabricated
    ]
    gold = [
        {"id": "g1", "text": "Works at NorthBank"},
        {"id": "g2", "text": "Has asthma"},
    ]
    sc = factual_scores(stored, gold)
    assert sc["correct_stored"] == 2 and sc["total_stored"] == 3
    assert sc["retained_gold"] == 1 and sc["total_gold"] == 2  # g1 counted once!
    assert sc["precision"] == pytest.approx(200.0 / 3.0)
    assert sc["recall"] == pytest.approx(50.0)
    p, r = sc["precision"], sc["recall"]
    assert sc["f1"] == pytest.approx(2 * p * r / (p + r))

    # Explicit retained flags fallback when no gold_id links are present.
    sc2 = factual_scores(
        [{"fact": "a", "correct": True}],
        [{"id": "1", "text": "a", "retained": True}, {"id": "2", "text": "b", "retained": False}],
    )
    assert sc2["precision"] == pytest.approx(100.0) and sc2["recall"] == pytest.approx(50.0)

    # Zero denominators -> None, not 0.
    empty = factual_scores([], [])
    assert empty["precision"] is None and empty["recall"] is None and empty["f1"] is None

    # Exact-claim helper works only on canonical atomic claims (not Token F1).
    ex = factual_scores_exact_claims(["The user runs.", "Owns a dog."], ["user runs", "likes tea"])
    assert ex["precision"] == pytest.approx(50.0) and ex["recall"] == pytest.approx(50.0)
    assert ex["f1"] == pytest.approx(50.0)


# ------------------------------------ 4. hallucination & knowledge updates
def test_hallucination_rate_credits_conversation_support():
    claims = [
        {"claim": "Vegetarian", "supported_by_memory": True, "supported_by_conversation": False},
        {"claim": "Lives in Seattle", "supported_by_memory": False, "supported_by_conversation": True},
        {"claim": "Won an Oscar", "supported_by_memory": False, "supported_by_conversation": False},
    ]
    hr = hallucination_rate(claims)
    assert hr["unsupported"] == 1 and hr["total_claims"] == 3
    assert hr["rate"] == pytest.approx(100.0 / 3.0)
    assert hallucination_rate([])["rate"] is None


def test_knowledge_update_accuracy_all_types():
    updates = [
        {"fact_id": "1", "update_type": "new", "correct": True},
        {"fact_id": "2", "update_type": "updated", "correct": True},
        {"fact_id": "3", "update_type": "contradictory", "correct": False},
        {"fact_id": "4", "update_type": "superseded", "correct": True},
        {"fact_id": "5", "update_type": "unchanged", "correct": True},
    ]
    res = knowledge_update_accuracy(updates)
    assert res["correct"] == 4 and res["total"] == 5 and res["accuracy"] == pytest.approx(80.0)
    assert res["by_type"]["contradictory"]["accuracy"] == 0.0
    assert res["by_type"]["updated"]["accuracy"] == 100.0
    assert knowledge_update_accuracy([])["accuracy"] is None


# ------------------------------------------------- 5. annotations loader
def test_annotations_loader_and_dataset_isolation(tmp_path):
    p = tmp_path / "ann.json"
    p.write_text(json.dumps({
        "dataset": "carecall",
        "retrieval": [{"dialog_id": "d1", "turn_idx": 1, "granularity": "node",
                       "relevant": {"Health#1": 2.0, "Health#2": 1.0}}],
    }), encoding="utf-8")
    bundle = load_annotations(p, expected_dataset="carecall")
    assert len(bundle.retrieval) == 1
    with pytest.raises(ValueError, match="does not match run dataset"):
        load_annotations(p, expected_dataset="msc")


# ------------------------------------------------- 6. statistical validation
def test_student_t_critical_matches_textbook_values():
    assert student_t_critical(1) == pytest.approx(12.7062, abs=1e-3)
    assert student_t_critical(5) == pytest.approx(2.5706, abs=1e-3)
    assert student_t_critical(10) == pytest.approx(2.2281, abs=1e-3)
    assert student_t_critical(30) == pytest.approx(2.0423, abs=1e-3)
    assert student_t_critical(100) == pytest.approx(1.9840, abs=1e-3)
    assert student_t_two_sided_pvalue(2.2281, 10) == pytest.approx(0.05, abs=1e-3)


def test_paired_t_test_and_bootstrap_edge_cases():
    # Significant improvement (higher is better).
    res = paired_t_test([12, 14, 15, 16, 18], [10, 11, 12, 12, 13], lower_is_better=False)
    assert res["n"] == 5 and res["direction"] == "improved" and res["significant"] is True
    assert res["mean_diff"] == pytest.approx(3.4)
    assert res["relative_improvement_pct"] == pytest.approx((15.0 - 11.6) / 11.6 * 100.0)
    assert res["ci_95_t"][0] < res["mean_diff"] < res["ci_95_t"][1]
    assert res["ci_95_bootstrap"][0] < res["mean_diff"] < res["ci_95_bootstrap"][1]

    # Directionality flipped for hallucination rate / memory tokens (lower is better).
    hr = paired_t_test([5, 4, 6, 3], [20, 18, 22, 19], lower_is_better=True)
    assert hr["direction"] == "improved" and hr["significant"] is True and hr["mean_diff"] < 0

    # Zero variance cases (no NaN / Inf).
    eq = paired_t_test([10, 10, 10], [10, 10, 10])
    assert eq["p_value"] == 1.0 and eq["t_stat"] == 0.0 and eq["significant"] is False
    const = paired_t_test([5, 5, 5], [2, 2, 2])
    assert const["p_value"] == 0.0 and const["t_stat"] is None and const["significant"] is True

    # Baseline mean == 0 -> relative_improvement_pct is None (no ZeroDivisionError).
    z = paired_t_test([1.0, 2.0], [0.0, 0.0])
    assert z["relative_improvement_pct"] is None

    # Insufficient samples.
    assert paired_t_test([1.0], [0.5])["status"] == "insufficient_samples"
    assert paired_t_test([], [])["status"] == "no_paired_samples"
    assert paired_bootstrap_ci([1.0]) is None
    # Deterministic bootstrap RNG.
    assert paired_bootstrap_ci([1, 2, 3, 4], seed=7) == paired_bootstrap_ci([1, 2, 3, 4], seed=7)


# ------------------------------ 7. end-to-end report, ranking, and --rescore
def test_ranked_retrieval_ids_and_trace_summary():
    trace = [
        {"type": "anchor", "category": "Work", "scores": {"Work#1": 0.4, "Work#2": 0.9},
         "start": [{"node_id": "Work#2", "reason": "anchor", "score": 0.9}]},
        {"type": "expand", "node_id": "Work#1", "via": "neighbour", "added": True},
        {"type": "memory_injected", "nodes": ["Work#1", "Work#2"]},
        {"type": "stop_reason", "reason": "sufficient"},
    ]
    items = [
        {"node_id": "Work#1", "session_id": 1},
        {"node_id": "Work#2", "session_id": 2},
    ]
    ranked, sids = _ranked_retrieval_ids("chainrsum", trace, items)
    assert ranked == ["Work#2", "Work#1"]  # Work#2 scored 0.9 > Work#1 0.4
    assert sids == ["session:2", "session:1"]
    assert _ranked_retrieval_ids("rsum", [], [{"id": "rsum"}]) == ([], [])
    assert _ranked_retrieval_ids("context_only", [], [{"id": "session:1"}, {"id": "session:2"}]) == (
        [], ["session:1", "session:2"]
    )
    ts = _trace_summary(trace, engine_name="chainrsum", retrieval_items=items)
    assert ts["ranked_nodes"] == ["Work#2", "Work#1"]


def test_evaluate_run_all_engines_and_rescore_cli(tmp_path):
    rows = [
        # Rsum (baseline)
        {"engine": "rsum", "dialog_id": "d1", "turn_idx": 1, "reference": "you work at bank",
         "prediction": "you work at bank", "memory_tokens": 120,
         "usage": {"total_calls": 1, "prompt_tokens": 200}, "trace_summary": {}},
        {"engine": "rsum", "dialog_id": "d2", "turn_idx": 1, "reference": "you are vegetarian",
         "prediction": "you eat meat", "memory_tokens": 130,
         "usage": {"total_calls": 1, "prompt_tokens": 210}, "trace_summary": {}},
        # Context-only
        {"engine": "context_only", "dialog_id": "d1", "turn_idx": 1, "reference": "you work at bank",
         "prediction": "bank job", "memory_tokens": 300,
         "usage": {"total_calls": 1, "prompt_tokens": 400},
         "trace_summary": {"retrieved_session_ids": ["session:1", "session:2"]}},
        # ChainRsum (includes an error row and missing-reference row to verify safe handling)
        {"engine": "chainrsum", "dialog_id": "d1", "turn_idx": 1, "reference": "you work at bank",
         "prediction": "you work at bank", "memory_tokens": 40,
         "usage": {"total_calls": 3, "prompt_tokens": 180},
         "trace_summary": {"stop_reason": "sufficient", "ranked_nodes": ["Work#2", "Work#1"],
                           "retrieved_session_ids": ["session:2", "session:1"],
                           "suf_steps": 1, "nbr_calls": 0}},
        {"engine": "chainrsum", "dialog_id": "d2", "turn_idx": 1, "reference": "you are vegetarian",
         "prediction": "you are vegetarian", "memory_tokens": 35,
         "usage": {"total_calls": 3, "prompt_tokens": 170},
         "trace_summary": {"stop_reason": "sufficient", "ranked_nodes": ["Health#2"],
                           "retrieved_session_ids": ["session:2"],
                           "suf_steps": 1, "nbr_calls": 0}},
        {"engine": "chainrsum", "dialog_id": "d2", "turn_idx": 3, "reference": None,
         "prediction": "ok", "memory_tokens": 0,
         "usage": {"total_calls": 2, "prompt_tokens": 80}, "trace_summary": {}},
        {"engine": "chainrsum", "dialog_id": "d2", "turn_idx": 5, "error": "timeout"},
    ]
    mem_rows = [
        {"engine": "rsum", "dialog_id": "d1",
         "write_usage": {"total_calls": 2, "prompt_tokens": 100, "completion_tokens": 20}},
        {"engine": "chainrsum", "dialog_id": "d1",
         "write_usage": {"total_calls": 4, "prompt_tokens": 160, "completion_tokens": 40}},
    ]
    ann_data = {
        "dataset": "msc",
        "retrieval": [
            {"dialog_id": "d1", "turn_idx": 1, "granularity": "node", "relevant": {"Work#1": 2.0}},
            {"dialog_id": "d2", "turn_idx": 1, "granularity": "node", "relevant": ["Health#2"]},
        ],
        "factual": [
            {"engine": "rsum", "dialog_id": "d1",
             "stored_facts": [{"fact": "bank", "correct": True, "gold_id": "g1"},
                              {"fact": "wrong", "correct": False}],
             "gold_facts": [{"id": "g1", "text": "bank"}, {"id": "g2", "text": "veg"}]},
            {"engine": "chainrsum", "dialog_id": "d1",
             "stored_facts": [{"fact": "bank", "correct": True, "gold_id": "g1"},
                              {"fact": "veg", "correct": True, "gold_id": "g2"}],
             "gold_facts": [{"id": "g1", "text": "bank"}, {"id": "g2", "text": "veg"}]},
        ],
        "hallucination": [
            {"engine": "rsum", "dialog_id": "d2", "turn_idx": 1,
             "claims": [{"claim": "eat meat", "supported_by_memory": False, "supported_by_conversation": False}]},
            {"engine": "chainrsum", "dialog_id": "d2", "turn_idx": 1,
             "claims": [{"claim": "vegetarian", "supported_by_memory": True, "supported_by_conversation": False}]},
        ],
        "knowledge_updates": [
            {"engine": "rsum", "dialog_id": "d2",
             "updates": [{"fact_id": "diet", "update_type": "updated", "expected_latest": "veg", "correct": False}]},
            {"engine": "chainrsum", "dialog_id": "d2",
             "updates": [{"fact_id": "diet", "update_type": "updated", "expected_latest": "veg", "correct": True}]},
        ],
    }
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(json.dumps(ann_data), encoding="utf-8")
    ann = load_annotations(ann_path, expected_dataset="msc")

    rep = evaluate_run(rows, mem_rows, dataset="msc", annotations=ann, ks=(1, 3, 5, 10), baseline="rsum")
    cr = rep["engines"]["chainrsum"]
    rs = rep["engines"]["rsum"]
    co = rep["engines"]["context_only"]

    assert cr["n"] == 3 and cr["n_errors"] == 1 and cr["n_answer_quality"] == 2
    assert cr["f1"] == pytest.approx(100.0)
    assert cr["retrieval"]["n"] == 2
    assert cr["retrieval"]["recall_at_k"]["1"] == pytest.approx(0.5)  # d1 hit at rank 2, d2 hit at rank 1
    assert cr["retrieval"]["recall_at_k"]["3"] == pytest.approx(1.0)
    assert cr["retrieval"]["mrr"] == pytest.approx(0.75)
    assert cr["factual"]["f1"] == pytest.approx(100.0)
    assert cr["hallucination"]["rate"] == pytest.approx(0.0)
    assert cr["knowledge_updates"]["accuracy"] == pytest.approx(100.0)

    # Rsum has N/A for node retrieval (never coerced to 0).
    assert rs["retrieval"]["mrr"] is None and rs["retrieval"]["na_reason"]
    assert co["retrieval"]["mrr"] is None and "node granularity" in co["retrieval"]["na_reason"]

    # Paired stats align strictly on shared samples (2 turns for f1/memory_tokens).
    st = rep["stats_vs_baseline"]["comparisons"]["chainrsum"]
    assert st["f1"]["n"] == 2 and st["f1"]["mean_diff"] > 0
    assert st["memory_tokens"]["n"] == 2 and st["memory_tokens"]["direction"] == "improved"

    md = render_markdown_report(rep)
    for required in (
        "Token F1", "BLEU-1", "BLEU-2", "Recall@1", "Recall@3", "Recall@5", "Recall@10",
        "MRR", "NDCG@1", "Factual Precision", "Factual Recall", "Factual F1",
        "Hallucination Rate", "Knowledge Update Acc", "Avg Memory Tokens",
        "Avg LLM Calls / Reply", "Avg Prompt Tokens / Reply",
        "Avg Prediction Words", "Avg Reference Words", "N/A", "Failed Samples",
    ):
        assert required in md

    # Test --rescore CLI end-to-end with zero LLM calls.
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps({"dataset": "msc", "model": "fake", "style": "chat"}))
    (run_dir / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (run_dir / "memories.jsonl").write_text("\n".join(json.dumps(m) for m in mem_rows) + "\n")
    args = SimpleNamespace(rescore=str(run_dir), dataset="msc", annotations=str(ann_path),
                           ks="1,3,5,10", baseline="rsum", bootstrap_samples=200, seed=42)
    assert run(args) == 0
    assert (run_dir / "summary.json").exists() and (run_dir / "report.md").exists()
    rescored = json.loads((run_dir / "summary.json").read_text())
    assert rescored["engines"]["chainrsum"]["retrieval"]["mrr"] == pytest.approx(0.75)


# ------------------------------------ BERTScore & selective injection
def test_bertscore_mocked_and_missing_package_graceful(monkeypatch):
    import sys
    from eval.metrics import score_bertscore

    # Mocked scorer scales 0..1 -> 0..100 and aligns None references cleanly.
    res = score_bertscore(
        ["hello world", "ignored", None],
        ["hi world", None, "there"],
        model_type="mock-model",
        scorer=lambda ps, rs: ([0.9, 0.2], [0.8, 0.1], [0.85, 0.15]),
    )
    assert res["available"] is True and res["n"] == 2
    assert res["mean_f1"] == pytest.approx(50.0)
    assert res["f1"] == [pytest.approx(85.0), None, pytest.approx(15.0)]

    # Simulate bert_score not installed.
    monkeypatch.setitem(sys.modules, "bert_score", None)
    na = score_bertscore(["a"], ["b"])
    assert na["available"] is False and na["mean_f1"] is None
    assert "not installed" in na["na_reason"]


def test_selective_injection_metric_and_bertscore_in_report():
    rows = [
        {"engine": "rsum", "dialog_id": "d1", "turn_idx": 1, "reference": "hello",
         "prediction": "hi", "memory_tokens": 120, "usage": {"total_calls": 1, "prompt_tokens": 200}},
        {"engine": "rsum", "dialog_id": "d1", "turn_idx": 3, "reference": "good",
         "prediction": "good", "memory_tokens": 120, "usage": {"total_calls": 1, "prompt_tokens": 210}},
        {"engine": "chainrsum", "dialog_id": "d1", "turn_idx": 1, "reference": "hello",
         "prediction": "hi", "memory_tokens": 0, "usage": {"total_calls": 2, "prompt_tokens": 100}},
        {"engine": "chainrsum", "dialog_id": "d1", "turn_idx": 3, "reference": "good",
         "prediction": "good", "memory_tokens": 40, "usage": {"total_calls": 3, "prompt_tokens": 180}},
    ]
    rep = evaluate_run(
        rows, [], dataset="msc", baseline="rsum", n_boot=200,
        bertscore_scorer=lambda ps, rs: ([0.8] * len(ps), [0.8] * len(ps), [0.8] * len(ps)),
    )
    assert rep["engines"]["rsum"]["zero_memory_rate"] == pytest.approx(0.0)
    assert rep["engines"]["chainrsum"]["zero_memory_rate"] == pytest.approx(50.0)
    assert rep["engines"]["chainrsum"]["zero_memory_turns"] == 1
    assert rep["engines"]["chainrsum"]["bertscore"]["f1"] == pytest.approx(80.0)
    md = render_markdown_report(rep)
    assert "BERTScore F1 (↑)" in md
    assert "% Zero-Memory Turns (↑)" in md
    assert "50.0%" in md and "0.0%" in md
    assert "Avg Write Calls / Dialog" in md

