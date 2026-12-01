from .base import MemoryEngine, Reply, Retrieval
from .baselines import ContextOnlyEngine
from .rsum import RsumEngine

ENGINES = {
    RsumEngine.name: RsumEngine,
    ContextOnlyEngine.name: ContextOnlyEngine,
}


def make_engine(name: str, llm, **kw) -> MemoryEngine:
    try:
        return ENGINES[name](llm, **kw)
    except KeyError:
        raise ValueError(f"unknown engine {name!r}; available: {sorted(ENGINES)}") from None


__all__ = ["MemoryEngine", "Reply", "Retrieval", "RsumEngine", "ContextOnlyEngine",
           "ENGINES", "make_engine"]
