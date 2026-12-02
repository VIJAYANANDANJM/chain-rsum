"""LoCoMo and probe-set loaders on tiny fixtures."""
from __future__ import annotations

import json

from app.dialogue import ASSISTANT, USER
from eval.datasets.base import NOT_MENTIONED
from eval.datasets.locomo import load_locomo
from eval.datasets.probes import load_probes
from eval.probes.specs import SPECS

LOCOMO = [{
    "sample_id": "conv-x",
    "conversation": {
        "speaker_a": "Asha", "speaker_b": "Ben",
        "session_1_date_time": "1:00 pm on 1 May, 2023",
        "session_1": [{"speaker": "Asha", "dia_id": "D1:1", "text": "I started pottery!"},
                      {"speaker": "Ben", "dia_id": "D1:2", "text": "Nice.", "blip_caption": "a photo of a vase"}],
        "session_2_date_time": "2:00 pm on 9 May, 2023",
        "session_2": [{"speaker": "Ben", "dia_id": "D2:1", "text": "I moved to Pune."}],
    },
    "qa": [
        {"question": "What did Asha start?", "answer": "pottery", "evidence": ["D1:1"], "category": 4},
        {"question": "When did Ben move?", "answer": 2023, "evidence": ["D2:1", "D1:2"], "category": 2},
        {"question": "What did Asha sell?", "adversarial_answer": "vases", "evidence": ["D1:1"], "category": 5},
    ],
}]


def test_locomo_loader(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps(LOCOMO), encoding="utf-8")
    [s] = load_locomo(path=p)
    assert s.id == "conv-x" and [x.session_id for x in s.sessions] == [1, 2]
    t0, t1 = s.sessions[0].turns
    assert t0.speaker == USER and t0.text == "[1:00 pm on 1 May, 2023] Asha: I started pottery!"
    assert t1.speaker == ASSISTANT and t1.text.endswith("[shares a photo: a photo of a vase]")
    assert s.sessions[1].turns[0].speaker == ASSISTANT  # Ben is speaker_b everywhere
    q1, q2, q3 = s.questions
    assert (q1.category, q1.answer, q1.evidence_sessions) == ("single-hop", "pottery", [1])
    assert (q2.category, q2.answer, q2.evidence_sessions) == ("temporal", "2023", [1, 2])
    assert q3.unanswerable and q3.answer == NOT_MENTIONED and q3.category == "adversarial"
    assert len(load_locomo(path=p, include_adversarial=False)[0].questions) == 2
    assert [q.category for q in load_locomo(path=p, categories=["temporal"])[0].questions] == ["temporal"]


def test_probe_set_file_and_loader():
    probes = load_probes()
    assert len(probes) == len(SPECS) == 40
    for s in probes:
        assert [x.session_id for x in s.sessions] == [1, 2, 3]
        assert [q.category for q in s.questions] == ["current", "previous", "unchanged", "unanswerable"]
        assert s.questions[3].unanswerable and s.questions[3].answer == NOT_MENTIONED
        assert all(t.text for x in s.sessions for t in x.turns)
    spec = {sp[0]: sp for sp in SPECS}
    p01 = probes[0]
    assert p01.questions[0].answer == spec["p01"][5] and p01.questions[1].answer == spec["p01"][7]


def test_reviewed_only_filter(tmp_path):
    data = json.loads(open(load_probes.__globals__["FILE"], encoding="utf-8").read())
    data["conversations"][0]["reviewed"] = True
    p = tmp_path / "p.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    assert [s.id for s in load_probes(path=p, reviewed_only=True)] == ["p01"]
