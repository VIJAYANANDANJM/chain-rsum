"""Dataset parsing and metrics (synthetic fixtures; no downloaded data needed)."""
from __future__ import annotations

import json

import pytest

from app.dialogue import ASSISTANT, USER
from eval.datasets.carecall import load_carecall
from eval.datasets.msc import parse_line
from eval.metrics import bleu, f1, score_pairs
from eval.runner import summarize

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
    assert s["rsum"]["n"] == 1 and s["rsum"]["avg_memory_tokens"] == 10


def test_trace_summary_overrides_and_extended_summarize():
    from types import SimpleNamespace
    from eval.runner import _build_chainrsum_cfg, _chainrsum_overrides, _trace_summary

    trace = [
        {"type": "categories_selected", "categories": ["Work"]},
        {"type": "sufficiency", "step": 1, "sufficient": False},
        {"type": "expand", "step": 1, "node_id": "Work#1", "added": True},
        {"type": "shared_jump", "step": 2, "targets": ["Health#1"]},
        {"type": "sufficiency", "step": 2, "sufficient": True},
        {"type": "dedupe", "removed_sentences": 2},
        {"type": "memory_injected", "nodes": ["Work#1", "Work#2"]},
        {"type": "stop_reason", "reason": "sufficient"},
    ]
    ts = _trace_summary(trace)
    assert ts["stop_reason"] == "sufficient" and ts["suf_steps"] == 2
    assert ts["nbr_calls"] == 1 and ts["shared_jumps"] == 1 and ts["dedupe_removed"] == 2
    assert ts["nodes"] == ["Work#1", "Work#2"]

    args = SimpleNamespace(gamma=0.7, K=5, anchors_per_chain=1, include_newest=False,
                           fixed_k=6, t_max=4, grounded=False)
    ov = _chainrsum_overrides(args)
    cfg = _build_chainrsum_cfg("chainrsum:V11", ov)
    assert cfg.gamma == 0.7 and cfg.K == 5 and cfg.fixed_k == 6 and cfg.grounded_pm is False
    assert cfg.sufficiency is False and cfg.include_newest is False

    rows = [{
        "engine": "chainrsum", "dialog_id": "d1", "turn_idx": 1,
        "prediction": "hi", "reference": "hi", "memory_tokens": 12,
        "usage": {"total_calls": 3, "prompt_tokens": 80, "completion_tokens": 10,
                  "latency_s": 0.5, "embed_calls": 1},
        "trace_summary": ts,
    }]
    mem_rows = [{
        "engine": "chainrsum", "dialog_id": "d1",
        "write_usage": {"total_calls": 4, "prompt_tokens": 100, "completion_tokens": 20, "embed_calls": 2},
    }]
    s = summarize(rows, mem_rows)["chainrsum"]
    assert s["avg_completion_tokens_per_reply"] == 10
    assert s["avg_latency_s_per_reply"] == 0.5
    assert s["avg_embed_calls_per_reply"] == 1
    assert s["avg_suf_steps_per_reply"] == 2 and s["avg_nbr_calls_per_reply"] == 1
    assert s["stop_reasons"] == {"sufficient": 1}
    assert s["avg_write_calls_per_dialog"] == 4 and s["avg_write_tokens_per_dialog"] == 120


def test_calibrate_gamma_evaluate_pairs():
    import numpy as np
    from scripts.calibrate_gamma import DIFF, EXTENDED_DIFF, EXTENDED_SAME, SAME, evaluate_pairs

    assert len(SAME) == 12 and len(DIFF) == 12
    assert len(SAME) + len(EXTENDED_SAME) == 38 and len(DIFF) + len(EXTENDED_DIFF) == 38

    class DummyEmb:
        provider, model = "fake", "dummy"

        def embed(self, texts):
            # SAME pairs (first 4 texts) match identically; DIFF pairs (last 4) are orthogonal.
            return np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    rep = evaluate_pairs([SAME[0]], [DIFF[0]], DummyEmb())
    assert rep["n_same"] == 1 and rep["n_diff"] == 1
    assert rep["best_accuracy"] == 1.0 and rep["default_gamma_accuracy"] == 1.0
