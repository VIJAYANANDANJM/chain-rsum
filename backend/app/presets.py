"""Demo presets. `health_work` is the worked example from spec §7.

S1: eats meat, bank analyst, wants to lose weight.
S2: became vegetarian, started running, promoted to manager.
Questions: A (diet -> Health v2), B (old job -> needs Work v1; Rsum should fail),
C (small talk -> no memory needed).
"""
from __future__ import annotations

from .dialogue import ASSISTANT, USER, Session, Turn


def _s(sid: int, lines: list[tuple[str, str]]) -> Session:
    return Session([Turn(sp, tx) for sp, tx in lines], session_id=sid)


HEALTH_WORK = {
    "id": "health_work",
    "title": "Health / Work (changing facts)",
    "sessions": [
        _s(1, [
            (USER, "Hi! I'm trying to get healthier this year."),
            (ASSISTANT, "That's a great goal! What does your routine look like right now?"),
            (USER, "Honestly, I eat meat pretty much every day, steak or chicken with most meals."),
            (ASSISTANT, "Got it. Is there something specific you want to change?"),
            (USER, "I want to lose some weight. It's hard though, I work long hours as an analyst at a bank."),
            (ASSISTANT, "Banking hours can be tough. We can find small changes that fit your schedule."),
        ]),
        _s(2, [
            (USER, "Big news since we last talked! I became vegetarian last month."),
            (ASSISTANT, "Wow, that's a big change! How are you finding it?"),
            (USER, "Really good. I also started running three times a week."),
            (ASSISTANT, "Running plus a vegetarian diet should help a lot with your weight goal."),
            (USER, "And at work, I got promoted to manager at the bank!"),
            (ASSISTANT, "Congratulations on the promotion! You must be thrilled."),
        ]),
    ],
    "questions": [
        {"id": "A", "text": "What should I cook tonight?",
         "expect": "vegetarian suggestion; ChainRsum injects Health v2 only"},
        {"id": "B", "text": "What was my job before the promotion?",
         "expect": "analyst at a bank; ChainRsum expands Work v2 -> v1; Rsum may lose it"},
        {"id": "C", "text": "Hello, how are you?",
         "expect": "no memory needed; ChainRsum retrieves nothing"},
    ],
}

PRESETS = {HEALTH_WORK["id"]: HEALTH_WORK}
