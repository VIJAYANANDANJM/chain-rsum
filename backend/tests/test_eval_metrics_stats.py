"""QA metrics and bootstrap statistics."""
from __future__ import annotations

import pytest

from eval.metrics import abstains, contains_answer, exact_match, score_qa_item
from eval.stats import bootstrap_ci, paired_diff, significant


def test_exact_and_contains():
    assert exact_match("The Bangalore.", "bangalore") == 1.0
    assert contains_answer("You moved to Bangalore for work last year.", "Bangalore") == 1.0
    assert contains_answer("You live in Chennai.", "Bangalore") == 0.0
    assert contains_answer("anything", "") == 0.0


@pytest.mark.parametrize("text,expected", [
    ("You haven't mentioned your blood type.", 1.0),
    ("I don't know that, you never told me.", 1.0),
    ("That was not mentioned in our conversations.", 1.0),
    ("Your blood type is O positive.", 0.0),
    ("I'm not aware of your house number.", 1.0),
])
def test_abstains(text, expected):
    assert abstains(text) == expected


def test_score_qa_item_unanswerable_uses_abstention():
    s = score_qa_item("You never told me your blood type.", "Not mentioned", unanswerable=True)
    assert s == {"em": 1.0, "f1": 1.0, "contains": 1.0, "abstained": 1.0}
    s = score_qa_item("It's B positive.", "Not mentioned", unanswerable=True)
    assert s["em"] == s["f1"] == 0.0
    s = score_qa_item("You used to live in Chennai with your parents.", "Chennai, with my parents", False)
    assert s["contains"] == 0.0 and 0 < s["f1"] < 1 and s["em"] == 0.0


def test_bootstrap_ci_resamples_dialogues():
    mean, lo, hi = bootstrap_ci({"d1": [1, 1, 1], "d2": [0, 0, 0], "d3": [1, 0]})
    assert mean == pytest.approx(4 / 8) and lo <= mean <= hi and lo < hi  # 4 ones of 8 items
    assert bootstrap_ci({"only": [0.5, 0.5]}) == (0.5, 0.5, 0.5)
    m, lo, hi = bootstrap_ci({})
    assert m != m  # NaN for no data


def test_paired_diff_only_uses_shared_items():
    a = {"d1": {"q1": 1, "q2": 1}, "d2": {"q1": 1}, "d3": {"q1": 0}}
    b = {"d1": {"q1": 0, "q2": 1}, "d2": {"q1": 0}, "d4": {"q1": 1}}
    mean, lo, hi, n = paired_diff(a, b)
    assert n == 3 and mean == pytest.approx(2 / 3)
    assert not significant(-0.1, 0.2) and significant(0.05, 0.3) and significant(-0.4, -0.1)
