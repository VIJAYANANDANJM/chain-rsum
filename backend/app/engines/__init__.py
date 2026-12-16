from .base import MemoryEngine, Reply, Retrieval
from .baselines import ContextOnlyEngine
from .chainrsum import ChainRsumEngine
from .rsum import RsumEngine
from ..pipeline.config import variant

ENGINES = {
    RsumEngine.name: RsumEngine,
    ContextOnlyEngine.name: ContextOnlyEngine,
    ChainRsumEngine.name: ChainRsumEngine,
}


def parse_engine_name(spec: str) -> tuple[str, str | None]:
    """'chainrsum:V4' -> ('chainrsum', 'V4'); 'rsum' -> ('rsum', None)."""
    name, _, var = spec.partition(":")
    if name not in ENGINES:
        raise ValueError(f"unknown engine {name!r}; available: {sorted(ENGINES)}")
    if var and name != ChainRsumEngine.name:
        raise ValueError(f"engine {name!r} has no variants")
    if var:
        variant(var)  # raises ValueError for unknown variants
    return name, var or None


def make_engine(spec: str, llm, **kw) -> MemoryEngine:
    name, var = parse_engine_name(spec)
    if var:
        kw["variant"] = var
    return ENGINES[name](llm, **kw)


__all__ = ["MemoryEngine", "Reply", "Retrieval", "RsumEngine", "ContextOnlyEngine",
           "ChainRsumEngine", "ENGINES", "make_engine", "parse_engine_name"]
