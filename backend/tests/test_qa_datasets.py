"""Tests for changing-facts probes, LoCoMo filters, QA metrics, and unified runner/report integration."""
from __future__ import annotations

import json

import pytest

from eval.datasets.base import NOT_MENTIONED
from eval.datasets.locomo import load_locomo
from eval.datasets.probes import FILE as PROBES_FILE, build_probes_annotations, load_probes
from eval.metrics import abstains, contains_answer, exact_match, score_qa_item
from eval.probes.specs import SPECS
from eval.report import evaluate_run, render_markdown_report
from eval.runner import _ranked_retrieval_ids


def test_probe_set_loader_specs_and_annotations():
    probes = load_probes()
    assert len(probes) == len(SPECS) == 40
    spec_by_id = {sp[0]: sp for sp in SPECS}
    for s in probes:
        assert [x.session_id for x in s.past_sessions] == [1, 2, 3]
        tgs = s.targets()
        assert len(tgs) == 4
        qm = s.meta["qa_meta"]
        assert [qm[t.turn_idx]["category"] for t in tgs] == [
            "current", "previous", "unchanged", "unanswerable"
        ]
        assert qm[3]["unanswerable"] and tgs[3].reference == NOT_MENTIONED
        assert all(t.text for x in s.past_sessions for t in x.turns)

    p01 = probes[0]
    assert p01.targets()[0].reference == spec_by_id["p01"][5]
    assert p01.targets()[1].reference == spec_by_id["p01"][7]

    only_prev = load_probes(n=2, categories=["previous"])
    assert len(only_prev) == 2
    assert [len(s.targets()) for s in only_prev] == [1, 1]
    assert only_prev[0].meta["qa_meta"][only_prev[0].targets()[0].turn_idx]["category"] == "previous"

    ann = build_probes_annotations([p01])
    assert ann.dataset == "probes"
    # 3 answerable questions have evidence_sessions; unanswerable is omitted (not fabricated).
    assert len(ann.retrieval) == 3
    assert ann.retrieval[0].relevant == ["session:3"]
    assert ann.retrieval[1].relevant == ["session:1"]


def test_reviewed_only_filter(tmp_path):
    data = json.loads(PROBES_FILE.read_text(encoding="utf-8"))
    data["conversations"][0]["reviewed"] = True
    p = tmp_path / "p.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    assert [s.id for s in load_probes(path=p, reviewed_only=True)] == ["p01"]


def test_locomo_optional_filters(tmp_path):
    locomo = [{
        "sample_id": "conv-x",
        "conversation": {
            "speaker_a": "Asha", "speaker_b": "Ben",
            "session_1_date_time": "1:00 pm on 1 May, 2023",
            "session_1": [{"speaker": "Asha", "dia_id": "D1:1", "text": "I started pottery!"}],
            "session_2_date_time": "2:00 pm on 9 May, 2023",
            "session_2": [{"speaker": "Ben", "dia_id": "D2:1", "text": "I moved to Pune."}],
        },
        "qa": [
            {"question": "What did Asha start?", "answer": "pottery", "evidence": ["D1:1"], "category": 4},
            {"question": "When did Ben move?", "answer": "2023", "evidence": ["D2:1"], "category": 2},
            {"question": "What did Asha sell?", "adversarial_answer": "vases", "evidence": ["D1:1"], "category": 5},
        ],
    }]
    p = tmp_path / "l.json"
    p.write_text(json.dumps(locomo), encoding="utf-8")

    default_samples = load_locomo(path=p)
    assert len(default_samples[0].targets()) == 2
    with_adv = load_locomo(path=p, include_adversarial=True)
    assert len(with_adv[0].targets()) == 3
    assert with_adv[0].meta["qa_meta"][2]["unanswerable"] is True
    assert with_adv[0].targets()[2].reference == NOT_MENTIONED

    only_temp = load_locomo(path=p, categories=["temporal"])
    assert len(only_temp[0].targets()) == 1
    assert only_temp[0].targets()[0].reference == "2023"


def test_qa_scoring_helpers_and_bm25_report():
    assert exact_match("The Bangalore", "bangalore") == 1.0
    assert contains_answer("You moved to Bangalore recently.", "Bangalore") == 1.0
    assert abstains("That was not mentioned in our earlier conversation.") == 1.0
    assert abstains("You live in Bangalore.") == 0.0

    unans = score_qa_item("I don't have information about your blood type.", NOT_MENTIONED, unanswerable=True)
    assert unans == {"em": 1.0, "f1": 1.0, "contains": 1.0, "abstained": 1.0}

    # BM25 ranked session retrieval ordering by score descending
    _, sids = _ranked_retrieval_ids(
        "bm25:5", [],
        [{"id": "utt:0", "session_id": 1, "score": 0.4},
         {"id": "utt:4", "session_id": 3, "score": 1.9},
         {"id": "utt:5", "session_id": 3, "score": 1.1}],
    )
    assert sids == ["session:3", "session:1"]

    probes = load_probes(n=1)
    ann = build_probes_annotations(probes)
    rows = [
        {"engine": "bm25:3", "dialog_id": "p01", "turn_idx": 0, "qa_category": "current", "unanswerable": False,
         "prediction": "You follow a vegetarian diet now.", "reference": "vegetarian",
         "memory_tokens": 20, "usage": {"total_calls": 1, "prompt_tokens": 40},
         "trace_summary": {"retrieved_session_ids": ["session:3", "session:1"]}},
        {"engine": "bm25:3", "dialog_id": "p01", "turn_idx": 3, "qa_category": "unanswerable", "unanswerable": True,
         "prediction": "You did not mention your blood type.", "reference": NOT_MENTIONED,
         "memory_tokens": 0, "usage": {"total_calls": 1, "prompt_tokens": 25},
         "trace_summary": {"retrieved_session_ids": []}},
        {"engine": "rsum", "dialog_id": "p01", "turn_idx": 0, "qa_category": "current", "unanswerable": False,
         "prediction": "You eat vegetarian food.", "reference": "vegetarian",
         "memory_tokens": 30, "usage": {"total_calls": 1, "prompt_tokens": 55},
         "trace_summary": {}},
        {"engine": "rsum", "dialog_id": "p01", "turn_idx": 3, "qa_category": "unanswerable", "unanswerable": True,
         "prediction": "Your blood type is O+.", "reference": NOT_MENTIONED,
         "memory_tokens": 30, "usage": {"total_calls": 1, "prompt_tokens": 55},
         "trace_summary": {}},
    ]
    report = evaluate_run(rows, dataset="probes", annotations=ann, ks=(1, 3), baseline="rsum", n_boot=200)
    bm = report["engines"]["bm25:3"]
    assert bm["qa"]["contains"] == pytest.approx(100.0)
    assert bm["retrieval"]["recall_at_k"]["1"] == pytest.approx(1.0)
    assert report["engines"]["rsum"]["qa"]["contains"] == pytest.approx(50.0)
    md = render_markdown_report(report)
    assert "QA Breakdown by Question Category" in md and "QA Contains" in md

