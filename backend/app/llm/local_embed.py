"""Offline embedding fallback using sentence-transformers (optional dependency).

Install with:  pip install -r backend/requirements-local.txt
"""
from __future__ import annotations

import numpy as np

DEFAULT_LOCAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class LocalEmbedClient:
    provider = "local"

    def __init__(self, model: str = ""):
        self.model = model or DEFAULT_LOCAL_MODEL
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - depends on optional install
            raise ImportError(
                "EMBED_PROVIDER=local needs sentence-transformers: "
                "pip install -r backend/requirements-local.txt"
            ) from e
        self._st = SentenceTransformer(self.model)

    def list_models(self) -> list[str]:
        return [self.model]

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._st.encode(texts, normalize_embeddings=True), dtype=np.float32)
