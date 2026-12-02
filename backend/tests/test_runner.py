"""Benchmark runner, report and cost estimate with a fake model (no network, no metrics claims)."""
from __future__ import annotations

import json

from app.dialogue import ASSISTANT, USER, Session, Turn
from app.llm.cache import CachedLLM
from eval.cost import estimate, format_estimate
from eval.report import format_summary
from eval.runner import RunConfig, WorkItem, WorkSample, load_work, read_jsonl, run
from tests.test_api import SmartFake
from tests.test_write_path import KeywordEmbed


def _qa_samples():
    sess = [Session([Turn(USER, "I work as an analyst at a bank."), Turn(ASSISTANT, "Nice!")], 1),
            Session([Turn(USER, "I got promoted to manager at the bank."), Turn(ASSISTANT, "Congrats!")], 2)]
    items = [WorkItem("q-current", [Turn(USER, "What is my job now?")], "manager", "current", "What is my job now?"),
             WorkItem("q-none", [Turn(USER, "What is my blood type?")], "Not mentioned", "unanswerable",
                      "What is my blood type?", unanswerable=True)]
    return [WorkSample("d1", sess, items), WorkSample("d2", sess, items)]


def test_qa_run_records_predictions_resumes_and_reports(tmp_path):
    fake = SmartFake()
    llm = CachedLLM(fake, db=None)
    cfg = RunConfig(dataset="probes", engines=["rsum", "chainrsum", "bm25"], n=2)
    out = tmp_path / "run1"
    summary = run(cfg, llm, KeywordEmbed(), out, samples=_qa_samples(), log=lambda m: None)
    rows = read_jsonl(out / "predictions.jsonl")
    assert len(rows) == 2 * 2 * 3 and all("prediction" in r for r in rows)
    cr = next(r for r in rows if r["engine"] == "chainrsum" and r["item_id"] == "q-current")
    assert cr["task"] == "qa" and cr["category"] == "current" and cr["retrieved"]
    assert {"node_id", "session_id", "role"} <= cr["retrieved"][0].keys()
    assert summary["task"] == "qa" and list(summary["engines"]) == ["rsum", "chainrsum", "bm25"]
    assert set(summary["engines"]["chainrsum"]["by_category"]) == {"current", "unanswerable"}
    assert len(summary["pairwise"]) == 3
    assert (out / "summary.md").exists() and (out / "predictions.csv").read_text().startswith("engine,")
    prog = json.loads((out / "progress.json").read_text())
    assert prog["status"] == "done" and prog["done"] == prog["total"] == 12

    calls_before = len(fake.kinds)
    run(cfg, llm, KeywordEmbed(), out, samples=_qa_samples(), log=lambda m: None)   # resume: nothing to do
    assert len(fake.kinds) == calls_before and len(read_jsonl(out / "predictions.jsonl")) == 12


def test_run_refuses_a_different_model_for_the_same_run(tmp_path):
    llm = CachedLLM(SmartFake(), db=None)
    cfg = RunConfig(dataset="probes", engines=["rsum"])
    run(cfg, llm, None, tmp_path / "r", samples=_qa_samples()[:1], log=lambda m: None)
    other = CachedLLM(SmartFake(), db=None)
    other.inner.model = "other-model"
    try:
        run(cfg, other, None, tmp_path / "r", samples=_qa_samples()[:1], log=lambda m: None)
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "model" in str(e)


def test_stop_request_ends_cleanly(tmp_path):
    llm = CachedLLM(SmartFake(), db=None)
    cfg = RunConfig(dataset="probes", engines=["rsum"])
    run(cfg, llm, None, tmp_path / "s", samples=_qa_samples(), should_stop=lambda: True, log=lambda m: None)
    assert json.loads((tmp_path / "s" / "progress.json").read_text())["status"] == "stopped"


def test_response_task_run(tmp_path):
    past = [Session([Turn(USER, "I eat meat daily."), Turn(ASSISTANT, "Okay.")], 1)]
    cur = [Turn(USER, "Any dinner ideas?")]
    samples = [WorkSample("m1", past, [WorkItem("1", cur, "Try a salad.", "response", cur[-1].text)])]
    cfg = RunConfig(dataset="msc", engines=["rsum", "context_only"])
    s = run(cfg, CachedLLM(SmartFake(), db=None), None, tmp_path / "m", samples=samples, log=lambda m: None)
    assert s["task"] == "response" and s["engines"]["rsum"]["n"] == 1
    assert "F1 (95% CI)" in format_summary(s)


def test_load_work_for_probes_and_cost_estimate():
    cfg = RunConfig(dataset="probes", n=3, categories=["previous", "current"])
    work = load_work(cfg)
    assert len(work) == 3 and {it.category for w in work for it in w.items} == {"previous", "current"}
    est = estimate(work, ["rsum", "chainrsum", "bm25"], "qa")
    assert est["items"] == 6 and est["per_engine"]["bm25"]["calls"] == 6
    assert est["per_engine"]["chainrsum"]["tokens"] > est["per_engine"]["rsum"]["tokens"] > 0
    assert "days of one Groq free-tier model" in format_estimate(est)
