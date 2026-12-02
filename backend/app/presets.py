"""Demo presets for Lab (each one demonstrates one part of the method).

- health_work: the worked example from spec §7 (versioning, A/B/C questions).
- job_history: a job and city that change three times; "what was my first job?" needs
  old versions that a single overwritten summary may lose.
- carecall_health: CareCall dialogue #0 from the real dataset (4 care calls); the Health
  topic fills up and splits into subtopics (design update D4). Needs the dataset.
"""
from __future__ import annotations

from .dialogue import ASSISTANT, USER, Session, Turn


def _s(sid: int, lines: list[tuple[str, str]]) -> Session:
    return Session([Turn(sp, tx) for sp, tx in lines], session_id=sid)


HEALTH_WORK = {
    "id": "health_work",
    "title": "Health / Work (changing facts)",
    "description": "Spec §7: diet and job change between two sessions; A uses the new diet, B needs the old job, C needs no memory.",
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

JOB_HISTORY = {
    "id": "job_history",
    "title": "Job history (many changes)",
    "description": "The user's job and city change three times. Questions about the first job and the previous city need older versions.",
    "sessions": [
        _s(1, [
            (USER, "Hi! I just started my first job, as a junior analyst at Infosys in Chennai."),
            (ASSISTANT, "Congratulations on your first job! How are you finding it?"),
            (USER, "It's good. On weekends I play cricket with my college friends."),
            (ASSISTANT, "That's a great way to unwind."),
        ]),
        _s(2, [
            (USER, "Big change: I moved to Bangalore and joined a startup as a data engineer."),
            (ASSISTANT, "Exciting! Startups move fast. How's Bangalore?"),
            (USER, "Traffic is terrible, but I like the work a lot more."),
            (ASSISTANT, "Glad the work is worth it."),
        ]),
        _s(3, [
            (USER, "I got promoted to lead engineer at the startup this week!"),
            (ASSISTANT, "Well deserved, congratulations!"),
            (USER, "I also started learning Japanese in the evenings."),
            (ASSISTANT, "Ganbatte! That's a fun language to learn."),
        ]),
        _s(4, [
            (USER, "News: I left the startup and joined Google as a senior engineer."),
            (ASSISTANT, "Wow, congratulations! Did you have to relocate?"),
            (USER, "Yes, I moved to Hyderabad last month."),
            (ASSISTANT, "Hope you're settling in well."),
        ]),
    ],
    "questions": [
        {"id": "Q1", "text": "Where do I work now?", "expect": "Google, senior engineer (newest version)"},
        {"id": "Q2", "text": "What was my very first job?", "expect": "junior analyst at Infosys (oldest version)"},
        {"id": "Q3", "text": "Which city did I live in before Hyderabad?", "expect": "Bangalore (previous version)"},
        {"id": "Q4", "text": "Which language am I learning?", "expect": "Japanese (unchanged since session 3)"},
    ],
}


def _carecall_health() -> dict | None:
    """CareCall dialogue #0 (needs data/raw/carecall). Built lazily from the dataset."""
    try:
        from eval.datasets.carecall import load_carecall
        sample = load_carecall(n=1)[0]
    except (FileNotFoundError, ImportError, IndexError):
        return None
    return {
        "id": "carecall_health",
        "title": "Care calls: health over 4 calls (real data)",
        "description": "CareCall dialogue #0. Health facts pile up over four calls until the Health topic splits into subtopics (Chains tab, Writes tab).",
        "sessions": sample.past_sessions,
        "questions": [
            {"id": "Q1", "text": "How am I managing my diabetes?", "expect": "exercise/walking, medicine, yeojoo (Diabetes subtopic)"},
            {"id": "Q2", "text": "Did I visit the hospital recently?", "expect": "yes, before the call (Healthcare subtopic)"},
            {"id": "Q3", "text": "What are my plans for today?", "expect": "a walk in the back mountain (Plan)"},
        ],
    }


PRESETS = {p["id"]: p for p in (HEALTH_WORK, JOB_HISTORY)}
LAZY_PRESETS = {"carecall_health": _carecall_health}


def get_preset(preset_id: str) -> dict | None:
    if preset_id in PRESETS:
        return PRESETS[preset_id]
    loader = LAZY_PRESETS.get(preset_id)
    return loader() if loader else None


def list_presets() -> list[dict]:
    """All presets with availability (dataset-based ones need their data downloaded)."""
    out = []
    for pid in [*PRESETS, *LAZY_PRESETS]:
        p = get_preset(pid)
        if p is None:
            out.append({"id": pid, "title": pid, "description": "Dataset not downloaded.", "sessions": 0,
                        "questions": [], "available": False})
        else:
            out.append({"id": p["id"], "title": p["title"], "description": p.get("description", ""),
                        "sessions": len(p["sessions"]), "questions": p["questions"], "available": True})
    return out
