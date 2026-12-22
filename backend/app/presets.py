"""Demo presets for Lab.

- health_work: worked example from spec §7 (diet & job changes; A/B/C questions).
- long_life_changes: 6-session longitudinal stress test (career/diet/relocation/pet/health).
- job_history: job & city change three times; oldest/previous/unchanged queries.
- carecall_health: CareCall dialogue #0 (4 care calls, D4 splits; needs downloaded dataset).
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

LONG_LIFE_CHANGES = {
    "id": "long_life_changes",
    "title": "6-Session Stress Test (history & cross-topic)",
    "description": "6 longitudinal sessions tracking job, city, diet, dog, and allergies with multi-hop and history queries.",
    "sessions": [
        _s(1, [
            (USER, "Hi! I'm starting out as a junior data analyst at NorthBank in Boston."),
            (ASSISTANT, "Nice to meet you! How is Boston treating you?"),
            (USER, "Cold winters, but I rent a studio near downtown. I eat steak and burgers most nights and have mild asthma."),
            (ASSISTANT, "Got it. Do you exercise much right now?"),
            (USER, "Not really, mostly commuting by subway."),
        ]),
        _s(2, [
            (USER, "Quick update: I got promoted to senior analyst at NorthBank, still in Boston."),
            (ASSISTANT, "Congrats on the promotion!"),
            (USER, "Thanks! I also switched to a pescatarian diet to cut down on red meat and started swimming twice a week for my asthma."),
            (ASSISTANT, "Swimming is often great for endurance and breathing."),
        ]),
        _s(3, [
            (USER, "Big move this month: I took a product manager job at CloudGrid and moved from Boston to Austin."),
            (ASSISTANT, "Austin is a big change from Boston!"),
            (USER, "Yeah, I bought a small townhouse with a yard and became fully vegetarian. My asthma has been much calmer."),
            (ASSISTANT, "Sounds like a healthy fresh start."),
        ]),
        _s(4, [
            (USER, "I adopted a rescue golden retriever named Milo! I walk Milo 5 km every morning, which keeps my asthma and fitness in great shape."),
            (ASSISTANT, "Daily walks with Milo sound like a wonderful routine for both of you."),
            (USER, "Work-wise, I moved up to engineering lead at CloudGrid in Austin, and I'm experimenting with being strictly vegan."),
            (ASSISTANT, "Congrats on leading the team and trying out vegan meals!"),
        ]),
        _s(5, [
            (USER, "Life got busy: I left CloudGrid to work as a freelance consultant from home in Austin, and I'm planning a two-week autumn trip to Japan."),
            (ASSISTANT, "Freelancing gives nice flexibility for a trip like Japan."),
            (USER, "True, though I discovered mild seasonal pollen allergies while walking Milo outdoors, so I take an antihistamine before our morning walks."),
            (ASSISTANT, "Smart to stay ahead of Austin pollen."),
        ]),
        _s(6, [
            (USER, "Latest chapter! I relocated from Austin to Seattle to join HarborAI as VP of Product."),
            (ASSISTANT, "Congratulations on becoming VP of Product in Seattle!"),
            (USER, "Thanks! I brought Milo along and moved into a condo near Green Lake. Also I stopped being strictly vegan and went back to vegetarian because of travel convenience."),
            (ASSISTANT, "Green Lake is a great spot for walks with Milo."),
        ]),
    ],
    "questions": [
        {"id": "A", "text": "Where do I live and what is my current job?",
         "expect": "Seattle condo near Green Lake and VP of Product at HarborAI (current state across 6 sessions)"},
        {"id": "B", "text": "What was my very first job title, employer, and city when we first started talking?",
         "expect": "Junior data analyst at NorthBank in Boston (Session 1; tests deep-chain P_nbr expansion vs Rsum overwrite)"},
        {"id": "C", "text": "Am I vegan right now, and how has my diet changed over time?",
         "expect": "No, back to vegetarian (meat -> pescatarian -> vegetarian -> vegan -> vegetarian)"},
        {"id": "D", "text": "How does my dog affect my exercise and health?",
         "expect": "Walks Milo 5 km daily for fitness/asthma; takes antihistamine for pollen during walks (cross-category link)"},
        {"id": "E", "text": "Thanks! By the way, what is 2 + 2?",
         "expect": "No memory needed; ChainRsum retrieves nothing"},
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


PRESETS = {p["id"]: p for p in (HEALTH_WORK, LONG_LIFE_CHANGES, JOB_HISTORY)}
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
            out.append({
                "id": pid, "title": pid, "description": "Dataset not downloaded.",
                "sessions": 0, "questions": [], "available": False,
            })
        else:
            out.append({
                "id": p["id"], "title": p["title"], "description": p.get("description", ""),
                "sessions": len(p["sessions"]), "questions": p["questions"], "available": True,
            })
    return out
