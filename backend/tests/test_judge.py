"""LLM judge and memory audit with a fake judge (parsing, position-bias rule, summaries)."""
from __future__ import annotations

import json

import pytest

from app.llm.base import ChatResult
from app.llm.cache import CachedLLM
from eval.judge import (judge_audit, judge_pairwise, judge_qa, judge_single, pairwise_outcome,
                        parse_score, summarize_judgements)
from eval.report import write_report
from eval.runner import RunConfig, read_jsonl, run
from tests.test_api import SmartFake
from tests.test_write_path import KeywordEmbed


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
            # prefer whichever response mentions "Reply" first -> consistent across orders
            r1 = p.split("response 1:")[1].split("response 2:")[0]
            out = "[[1]]" if "chainrsum-marker" in r1 else "[[4]]" if "chainrsum-marker" in p.split("response 2:")[1] else "[[2]]"
        elif "grading an AI assistant" in p:
            out = json.dumps({"correct": "not mentioned" not in p.split("[Reference answer]")[1].lower(), "reason": "x"})
        else:
            out = json.dumps({"statements": [{"text": "works at a bank", "label": "correct"},
                                             {"text": "likes jazz", "label": "fabricated"}], "missing": ["diet"]})
        return ChatResult(text=out, provider=self.provider, model=self.model)


@pytest.fixture
def run_dir(tmp_path):
    out = tmp_path / "r"
    cfg = RunConfig(dataset="probes", engines=["rsum", "chainrsum"], n=2, max_questions=2)
    run(cfg, CachedLLM(SmartFake(), db=None), KeywordEmbed(), out, log=lambda m: None)
    # mark chainrsum's answers so the fake pairwise judge can prefer them
    rows = read_jsonl(out / "predictions.jsonl")
    for r in rows:
        if r["engine"] == "chainrsum":
            r["prediction"] += " chainrsum-marker"
    (out / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return out


def test_parse_score_and_pairwise_rule():
    assert parse_score("good [[85]]") == 85 and parse_score("[[7]] then [[90]]") == 90
    assert parse_score("no score") is None and parse_score("[[150]]") is None
    assert parse_score("[[3]]", 1, 4) == 3
    assert pairwise_outcome(1, 4) == "a"        # A first & preferred; swapped: response 2 (=A) preferred
    assert pairwise_outcome(4, 1) == "b"
    assert pairwise_outcome(1, 1) == "tie"      # position bias: always picks response 1
    assert pairwise_outcome(None, 4) == "tie"


def test_single_pairwise_qa_audit_and_summary(run_dir):
    j = CachedLLM(FakeJudge(), db=None)
    judge_single(j, run_dir)
    judge_pairwise(j, run_dir, "chainrsum", "rsum")
    judge_qa(j, run_dir)
    judge_audit(j, run_dir, max_items=10)
    n_single = len(read_jsonl(run_dir / "judge_single.jsonl"))
    assert n_single == 8
    judge_single(j, run_dir)                                  # resumable: nothing new
    assert len(read_jsonl(run_dir / "judge_single.jsonl")) == n_single

    s = summarize_judgements(run_dir)
    assert s["single"]["rsum"]["mean"] == 82 and s["single"]["chainrsum"]["n"] == 4
    assert s["pairwise"]["chainrsum vs rsum"]["a"] == 4 and s["pairwise"]["chainrsum vs rsum"]["a_win_rate"] == 1.0
    assert set(s["qa"]) == {"rsum", "chainrsum"}
    assert s["audit"]["rsum"]["fabricated_pct"] == 50.0 and s["audit"]["chainrsum"]["missing_per_memory"] == 1.0

    summary = write_report(run_dir)
    assert summary["judge"]["single"]["rsum"]["mean"] == 82
    assert "### LLM judge" in (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "retrieval" in summary["engines"]["chainrsum"]
    assert "### Retrieval" in (run_dir / "summary.md").read_text(encoding="utf-8")


def test_single_judge_gets_context_and_persona_placeholders(run_dir):
    fj = FakeJudge()
    judge_single(CachedLLM(fj, db=None), run_dir, max_items=1)
    p = fj.prompts[0]
    assert "Conversation Context:" in p and "Assistant Response:" in p and "[[score]]" in p
