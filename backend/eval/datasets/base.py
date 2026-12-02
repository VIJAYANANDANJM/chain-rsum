"""Common sample format for dialogue-response benchmarks (MSC, CareCall)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from app.config import get_settings
from app.dialogue import ASSISTANT, Session, Turn


@dataclass
class Target:
    turn_idx: int          # index of the reference turn in the current session
    context: list[Turn]    # current-session turns before it (ends with a user turn)
    reference: str         # gold assistant response


@dataclass
class DialogueSample:
    id: str
    past_sessions: list[Session]   # written to memory before evaluation
    current: Session               # evaluation session (e.g. session 5)
    meta: dict = field(default_factory=dict)  # personas, gold summaries, ...

    def targets(self) -> list[Target]:
        """Every assistant turn that follows a user turn is a prediction target."""
        out = []
        turns = self.current.turns
        for i, t in enumerate(turns):
            if t.speaker == ASSISTANT and i > 0 and turns[i - 1].speaker != ASSISTANT:
                out.append(Target(i, turns[:i], t.text))
        return out


def raw_dir(name: str) -> Path:
    return get_settings().data_dir / "raw" / name


# ---------------------------------------------------------------- QA benchmarks
NOT_MENTIONED = "Not mentioned in the conversation."


@dataclass
class QAItem:
    """One memory question asked after all sessions were written (LoCoMo, probe set)."""
    id: str
    question: str
    answer: str                         # gold answer (NOT_MENTIONED for unanswerable)
    category: str                       # e.g. single-hop, temporal, current, previous
    evidence_sessions: list = field(default_factory=list)  # session ids holding the evidence
    evidence: list = field(default_factory=list)            # finer-grained refs (e.g. "D2:8")
    unanswerable: bool = False          # correct behaviour = say it was not mentioned


@dataclass
class QASample:
    id: str
    sessions: list[Session]             # written to memory first, in order
    questions: list[QAItem]
    meta: dict = field(default_factory=dict)
