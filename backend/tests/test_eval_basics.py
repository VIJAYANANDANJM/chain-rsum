"""Dataset parsing and metrics (synthetic fixtures; no downloaded data needed)."""
from __future__ import annotations

import json

import pytest

from app.dialogue import ASSISTANT, USER
from eval.datasets.carecall import load_carecall
from eval.datasets.msc import parse_line
from eval.metrics import bleu, f1, score_pairs
from eval.report import summarize

MSC_LINE = {
    "previous_dialogs": [
        {"dialog": [{"text": "I have a jeep."}, {"text": "Nice, I run."}], "time_num": 3,
         "time_unit": "days"},
        {"dialog": [{"text": "Still driving?"}, {"text": "Yes."}, {"text": "Cool."}]},
    ],
    "dialog": [
        {"id": "Speaker 1", "text": "How was the gym?"},
        {"id": "Speaker 2", "text": "Great, thanks!"},
        {"id": "Speaker 1", "text": "Want to go again?"},
        {"id": "Speaker 2", "text": "Sure."},
    ],
    "metadata": {"initial_data_id": "test_0", "session_id": 2},
    "personas": [["I own a Jeep."], ["I run."]],
}


def test_msc_parse_roles_and_targets():
    s = parse_line(MSC_LINE, 0)
    assert s.id == "msc-test_0" and s.current.session_id == 3
    assert [t.speaker for t in s.past_sessions[1].turns] == [USER, ASSISTANT, USER]
    tg = s.targets()
    assert [t.turn_idx for t in tg] == [1, 3]
    assert tg[1].reference == "Sure." and tg[1].context[-1].text == "Want to go again?"
    assert s.past_sessions[0].meta["time_unit"] == "days"


def test_carecall_loader(tmp_path):
    def sess(i):
        return {"guid": f"interactive-7-S{i}", "memory": [], "summary": [f"fact {i}"],
                "dialogue": [{"role": "system", "text": "Hello, how are you?"},
                             {"role": "user", "text": "Fine."},
                             {"role": "system", "text": "Did you eat?"}]}
    data = [[sess(i) for i in range(1, 6)], [sess(1), sess(2)]]
    p = tmp_path / "cc.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    out = load_carecall(session=5, path=p)
    assert len(out) == 1 and out[0].id == "carecall-interactive-7"
    assert len(out[0].past_sessions) == 4 and out[0].current.session_id == 5
    assert out[0].current.turns[0].speaker == ASSISTANT
    assert [t.turn_idx for t in out[0].targets()] == [2]   # first greeting has no user turn before it


def test_f1():
    assert f1("The cat sat.", "a cat sat") == pytest.approx(1.0)
    assert f1("dog", "cat") == 0.0
    assert f1("cat dog", "cat") == pytest.approx(2 * 0.5 * 1 / 1.5)


def test_bleu():
    assert bleu("the cat sat on the mat", "the cat sat on the mat", 2) == pytest.approx(1.0)
    assert bleu("cat", "the cat sat on the mat", 1) == pytest.approx(1 * 2.718281828 ** (1 - 6))
    assert 0 < bleu("the cat ran", "the cat sat", 2) < bleu("the cat ran", "the cat sat", 1)


def test_score_pairs_and_summarize():
    m = score_pairs(["hello there"], ["hello there"])
    assert m["f1"] == pytest.approx(100) and m["n"] == 1
    rows = [
        {"engine": "rsum", "dialog_id": "d1", "turn_idx": 1, "prediction": "hi", "reference": "hi",
         "memory_tokens": 10, "usage": {"total_calls": 1, "prompt_tokens": 50}},
        {"engine": "rsum", "dialog_id": "d1", "turn_idx": 3, "error": "boom"},
    ]
    s = summarize(rows)
    assert s["task"] == "response" and s["errors"] == 1
    assert s["engines"]["rsum"]["n"] == 1 and s["engines"]["rsum"]["avg_memory_tokens"] == 10
    assert s["engines"]["rsum"]["f1"]["mean"] == 100.0
