"""Structured ground-truth annotation schemas and loader for ChainRsum evaluation.

Never fabricates labels. Researchers populate JSON files conforming to this schema
when evaluating metrics that MSC and CareCall do not natively provide:
  - retrieval:         per-(dialog_id, turn_idx) relevant memory IDs (binary or graded)
  - factual:           per-(engine, dialog_id) stored-fact & gold-fact verdicts
  - hallucination:     per-(engine, dialog_id, turn_idx) claim support verdicts
  - knowledge_updates: per-(engine, dialog_id) latest-state update verdicts

All annotations may specify `dataset` (e.g. "msc" | "carecall"). When loaded for a
specific dataset, entries belonging to a different dataset raise a ValueError so
datasets are never mixed accidentally.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


UpdateType = Literal["new", "updated", "contradictory", "superseded", "unchanged"]
Granularity = Literal["node", "session"]


class RetrievalAnnotation(BaseModel):
    dialog_id: str
    turn_idx: int
    granularity: Granularity = "node"
    # Mapping {id: relevance_grade >= 0} for graded NDCG, or list of IDs for binary relevance.
    relevant: dict[str, float] | list[str]
    annotator: str = ""
    notes: str = ""

    @field_validator("relevant")
    @classmethod
    def _check_relevant(cls, v):
        if isinstance(v, dict):
            for k, grade in v.items():
                if not str(k).strip():
                    raise ValueError("empty relevant item id")
                if float(grade) < 0:
                    raise ValueError(f"relevance grade must be >= 0 for {k!r}")
        else:
            if any(not str(i).strip() for i in v):
                raise ValueError("empty relevant item id")
        return v


class StoredFactVerdict(BaseModel):
    fact: str
    correct: bool
    gold_id: str | None = None
    source: str = ""
    notes: str = ""


class GoldFact(BaseModel):
    id: str
    text: str
    # Optional when StoredFactVerdict.gold_id links are provided; used otherwise.
    retained: bool | None = None


class FactualAnnotation(BaseModel):
    engine: str
    dialog_id: str
    stored_facts: list[StoredFactVerdict] = Field(default_factory=list)
    gold_facts: list[GoldFact] = Field(default_factory=list)
    annotator: str = ""
    notes: str = ""


class ClaimVerdict(BaseModel):
    claim: str
    supported_by_memory: bool
    supported_by_conversation: bool
    evidence_ref: str = ""
    notes: str = ""


class HallucinationAnnotation(BaseModel):
    engine: str
    dialog_id: str
    turn_idx: int
    claims: list[ClaimVerdict] = Field(default_factory=list)
    annotator: str = ""
    notes: str = ""


class KnowledgeUpdateItem(BaseModel):
    fact_id: str
    category: str = ""
    update_type: UpdateType
    expected_latest: str
    previous_value: str = ""
    correct: bool
    notes: str = ""


class KnowledgeUpdateAnnotation(BaseModel):
    engine: str
    dialog_id: str
    updates: list[KnowledgeUpdateItem] = Field(default_factory=list)
    annotator: str = ""
    notes: str = ""


class AnnotationBundle(BaseModel):
    schema_version: str = "1.0"
    dataset: str | None = None
    retrieval: list[RetrievalAnnotation] = Field(default_factory=list)
    factual: list[FactualAnnotation] = Field(default_factory=list)
    hallucination: list[HallucinationAnnotation] = Field(default_factory=list)
    knowledge_updates: list[KnowledgeUpdateAnnotation] = Field(default_factory=list)

    def retrieval_map(self) -> dict[tuple[str, int], RetrievalAnnotation]:
        return {(a.dialog_id, a.turn_idx): a for a in self.retrieval}

    def factual_map(self) -> dict[tuple[str, str], FactualAnnotation]:
        return {(a.engine, a.dialog_id): a for a in self.factual}

    def hallucination_map(self) -> dict[tuple[str, str, int], HallucinationAnnotation]:
        return {(a.engine, a.dialog_id, a.turn_idx): a for a in self.hallucination}

    def update_map(self) -> dict[tuple[str, str], KnowledgeUpdateAnnotation]:
        return {(a.engine, a.dialog_id): a for a in self.knowledge_updates}


def load_annotations(path: Path | str, *, expected_dataset: str | None = None) -> AnnotationBundle:
    """Load and validate an annotation JSON bundle (never mixes datasets)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"annotation file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    bundle = AnnotationBundle.model_validate(raw)
    if expected_dataset and bundle.dataset and bundle.dataset.lower() != expected_dataset.lower():
        raise ValueError(
            f"annotation dataset {bundle.dataset!r} does not match run dataset {expected_dataset!r}"
        )
    return bundle


# ------------------------------------ dataset annotation capability audit
DATASET_CAPABILITIES: dict[str, dict] = {
    "msc": {
        "native_answer_quality": True,
        "native_efficiency": True,
        "native_retrieval_relevance": False,
        "native_factual_verdicts": False,
        "native_hallucination_claims": False,
        "native_knowledge_updates": False,
        "notes": (
            "MSC provides multi-session dialogues, gold Session-N replies, and static persona "
            "lists, but no turn-to-node relevance labels, claim-level hallucination verdicts, "
            "atomic factual extraction gold, or typed state-update annotations."
        ),
    },
    "carecall": {
        "native_answer_quality": True,
        "native_efficiency": True,
        "native_retrieval_relevance": False,
        "native_factual_verdicts": False,
        "native_hallucination_claims": False,
        "native_knowledge_updates": False,
        "notes": (
            "CareCall (machine-translated English) provides gold per-session `memory[]` and "
            "`summary[]` strings in Session.meta, which assist researchers during manual "
            "annotation, but does not provide turn-level retrieval relevance labels, verified "
            "atomic-claim verdicts against stored summaries, hallucination claim labels, or "
            "typed update-accuracy labels."
        ),
    },
    "locomo": {
        "native_answer_quality": True,
        "native_efficiency": True,
        "native_retrieval_relevance": True,
        "native_factual_verdicts": False,
        "native_hallucination_claims": False,
        "native_knowledge_updates": False,
        "notes": (
            "LoCoMo provides 10 long-horizon dialogues (19-32 sessions each), gold QA answers "
            "(categories 1-4; category 5 is adversarial/unanswerable and excluded from answer "
            "overlap scoring), and native human-authored `evidence` turn IDs (`D{s}:{t}`), "
            "which map automatically to session-level retrieval ground truth (`session:{s}`). "
            "Factual P/R/F1, Hallucination Rate, and typed Knowledge Update Accuracy still "
            "require manual claim/update annotations."
        ),
    },
    "probes": {
        "native_answer_quality": True,
        "native_efficiency": True,
        "native_retrieval_relevance": True,
        "native_factual_verdicts": False,
        "native_hallucination_claims": False,
        "native_knowledge_updates": False,
        "notes": (
            "Changing-facts probes provide 40 3-session conversations with 160 gold QA targets "
            "(40 each of current, previous, unchanged, unanswerable) derived from hand-written "
            "specs, plus native `evidence_sessions` on answerable questions for session-level "
            "retrieval metrics. Claim-level Factual F1, Hallucination Rate, and stored-memory "
            "Knowledge Update verdicts require manual or audited annotations."
        ),
    },
}

