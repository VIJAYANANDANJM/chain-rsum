"""Tests for LLM-as-judge (single, pairwise, QA, audit), cost estimator, and CSV export."""
from __future__ import annotations

import json

import pytest

from app.llm.base import ChatResult
from app.llm.cache import CachedLLM
from eval.cost import estimate, format_estimate
from eval.datasets.probes import load_probes
from eval.judge import (
    judge_audit,
    judge_pairwise,
    judge_qa,
    judge_single,
    pairwise_outcome,
    parse_score,
    summarize_judgements,
)
from eval.report import predictions_csv
from eval.runner import _read_jsonl, rescore_run_dir


class FakeJudge:
    provider, model = "fake", "judge-lite"

    def __init__(self):
        self.prompts: list[str] = []

    def chat(self, messages, temperature=0.0, json_mode=False, max_tokens=None):
        p = messages[-1]["content"]
        self.prompts.append(p)
        if "rate the Assistant Response" in p:
            out = "Natural and consistent. [[82]]"
        elif "Response 1 is better" in p:
            r1 = p.split("response 1:")[1].split("response 2:")[0]
            r2 = p.split("response 2:")[1]
            out = "[[1]]" if "chainrsum-marker" in r1 else "[[4]]" if "chainrsum-marker" in r2 else "[[2]]"
        elif "grading an AI assistant" in p:
            ref_part = p.split("[Reference answer]")[1].lower()
            out = json.dumps({"correct": "not mentioned" not in ref_part, "reason": "x"})
        else:
            out = json.dumps({
                "statements": [
                    {"text": "eats vegetarian", "label": "correct"},
                    {"text": "likes jazz", "label": "fabricated"},
                ],
                "missing": ["allergy"],
            })
        return ChatResult(text=out, provider=self.provider, model=self.model)


@pytest.fixture
def run_dir(tmp_path):
    out = tmp_path / "r"
    out.mkdir()
    samples = load_probes(n=2)
    (out / "config.json").write_text(json.dumps({
        "run_id": "test-run", "dataset": "probes", "session": 0, "n": 2,
        "engines": ["rsum", "chainrsum"], "style": "paper",
        "provider": "fake", "model": "fake-llm",
    }), encoding="utf-8")

    preds = []
    mems = []
    for s in samples:
        mems.append({"engine": "rsum", "dialog_id": s.id, "state": {"memory": "Rsum summary text"}})
        mems.append({"engine": "chainrsum", "dialog_id": s.id, "state": {
            "categories": [{"name": "Diet", "status": "active"}],
            "chains": {"Diet": [{"text": "Became vegetarian"}]},
        }})
        for tg in s.targets()[:2]:
            qm = s.meta["qa_meta"][tg.turn_idx]
            for eng, suffix in (("rsum", ""), ("chainrsum", " chainrsum-marker")):
                preds.append({
                    "engine": eng, "dialog_id": s.id, "turn_idx": tg.turn_idx,
                    "qa_category": qm["category"], "unanswerable": qm["unanswerable"],
                    "query": tg.context[-1].text, "reference": tg.reference,
                    "prediction": f"Answer {tg.reference}{suffix}", "memory_tokens": 12,
                    "usage": {"total_calls": 1, "prompt_tokens": 30},
                    "trace_summary": {"stop_reason": "sufficient"},
                })
    (out / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in preds), encoding="utf-8")
    (out / "memories.jsonl").write_text("".join(json.dumps(m) + "\n" for m in mems), encoding="utf-8")
    return out


def test_parse_score_and_pairwise_rule():
    assert parse_score("good [[85]]") == 85 and parse_score("[[7]] then [[90]]") == 90
    assert parse_score("no score") is None and parse_score("[[150]]") is None
    assert parse_score("[[3]]", 1, 4) == 3
    assert pairwise_outcome(1, 4) == "a"
    assert pairwise_outcome(4, 1) == "b"
    assert pairwise_outcome(1, 1) == "tie"
    assert pairwise_outcome(None, 4) == "tie"


def test_single_pairwise_qa_audit_summary_and_csv(run_dir):
    j = CachedLLM(FakeJudge(), db=None)
    judge_single(j, run_dir)
    judge_pairwise(j, run_dir, "chainrsum", "rsum")
    judge_qa(j, run_dir)
    judge_audit(j, run_dir, max_items=10)

    n_single = len(_read_jsonl(run_dir / "judge_single.jsonl"))
    assert n_single == 8
    judge_single(j, run_dir)  # resumable: nothing appended
    assert len(_read_jsonl(run_dir / "judge_single.jsonl")) == n_single

    s = summarize_judgements(run_dir)
    assert s["single"]["rsum"]["mean"] == 82 and s["single"]["chainrsum"]["n"] == 4
    assert s["pairwise"]["chainrsum vs rsum"]["a"] == 4
    assert s["pairwise"]["chainrsum vs rsum"]["a_win_rate"] == 1.0
    assert set(s["qa"]) == {"rsum", "chainrsum"}
    assert s["audit"]["rsum"]["fabricated_pct"] == 50.0
    assert s["audit"]["chainrsum"]["missing_per_memory"] == 1.0

    summary = rescore_run_dir(run_dir, quiet=True)
    assert summary["judge"]["single"]["rsum"]["mean"] == 82
    md = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "LLM Judge Summary" in md and "Recall@1" in md

    csv_text = predictions_csv(run_dir)
    assert "judge_single" in csv_text and "chainrsum-marker" in csv_text and "82" in csv_text


def test_single_judge_gets_context_and_cost_estimator(run_dir):
    fj = FakeJudge()
    judge_single(CachedLLM(fj, db=None), run_dir, max_items=1)
    p = fj.prompts[0]
    assert "Conversation Context:" in p and "Assistant Response:" in p and "[[score]]" in p

    samples = load_probes(n=2)
    est = estimate(samples, ["rsum", "bm25:5", "chainrsum", "context_only"])
    assert est["samples"] == 2 and est["items"] == 8 and est["calls"] > 0
    txt = format_estimate(est)
    assert "bm25:5" in txt and "chainrsum" in txt

