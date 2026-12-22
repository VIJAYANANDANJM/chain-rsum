"""Common sample format for dialogue-response benchmarks (MSC, CareCall)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from app.config import get_settings
from app.dialogue import ASSISTANT, Session, Turn

NOT_MENTIONED = "Not mentioned in the conversation."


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
    qa_targets: list[Target] | None = None    # set for QA benchmarks (e.g. LoCoMo)

    def targets(self) -> list[Target]:
        """Return QA targets when provided; otherwise every assistant turn after a user turn."""
        if self.qa_targets is not None:
            return list(self.qa_targets)
        out = []
        turns = self.current.turns
        for i, t in enumerate(turns):
            if t.speaker == ASSISTANT and i > 0 and turns[i - 1].speaker != ASSISTANT:
                out.append(Target(i, turns[:i], t.text))
        return out


def raw_dir(name: str) -> Path:
    return get_settings().data_dir / "raw" / name
