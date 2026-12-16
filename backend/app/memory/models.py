"""ChainRsum memory data model (spec §4.2)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Category:
    name: str
    description: str                 # example facts at creation; embedded with the name
    embedding: np.ndarray | None = None
    created_session: int | str | None = None


@dataclass
class Node:
    """One saved version of a category's recursive summary. Never modified after append."""
    category: str
    version: int                     # 1 = oldest
    session_id: int | str            # session after which this node was written
    text: str                        # recursive summary, capped at K sentences
    delta: str = ""                  # "what changed in this version"
    embedding: np.ndarray | None = None
    source_refs: list = field(default_factory=list)   # [session_id, ...] for detail recovery
    shared_with: list[str] = field(default_factory=list)  # other categories this node links to
    created_at: str = ""             # UTC "YYYY-MM-DD HH:MM:SS", set by the store

    @property
    def node_id(self) -> str:
        return f"{self.category}#{self.version}"

    def to_dict(self, with_embedding: bool = False) -> dict:
        d = {"node_id": self.node_id, "category": self.category, "version": self.version,
             "session_id": self.session_id, "text": self.text, "delta": self.delta,
             "source_refs": self.source_refs, "shared_with": self.shared_with,
             "created_at": self.created_at}
        if with_embedding and self.embedding is not None:
            d["embedding"] = self.embedding.tolist()
        return d
