from .base import MemoryEngine, Reply, Retrieval
from .baselines import BM25Engine, ContextOnlyEngine
from .chainrsum import ChainRsumEngine
from .rsum import RsumEngine
from ..pipeline.config import variant

ENGINES = {
    RsumEngine.name: RsumEngine,
    ContextOnlyEngine.name: ContextOnlyEngine,
    ChainRsumEngine.name: ChainRsumEngine,
    BM25Engine.name: BM25Engine,
}


def parse_engine_name(spec: str) -> tuple[str, str | None]:
    """'chainrsum:V4' -> ('chainrsum', 'V4'); 'bm25:5' -> ('bm25', '5'); 'rsum' -> ('rsum', None)."""
    name, _, var = spec.partition(":")
    if name not in ENGINES:
        raise ValueError(f"unknown engine {name!r}; available: {sorted(ENGINES)}")
    if var and name == BM25Engine.name:
        if not var.isdigit() or int(var) < 1:
            raise ValueError(f"bm25 takes a number of utterances, e.g. bm25:5 (got {var!r})")
        return name, var
    if var and name != ChainRsumEngine.name:
        raise ValueError(f"engine {name!r} has no variants")
    if var:
        variant(var)  # raises ValueError for unknown variants
    return name, var or None


def make_engine(spec: str, llm, **kw) -> MemoryEngine:
    name, var = parse_engine_name(spec)
    if var and name == BM25Engine.name:
        kw["k"] = int(var)
    elif var:
        kw["variant"] = var
    return ENGINES[name](llm, **kw)


__all__ = ["MemoryEngine", "Reply", "Retrieval", "RsumEngine", "ContextOnlyEngine", "BM25Engine",
           "ChainRsumEngine", "ENGINES", "make_engine", "parse_engine_name"]
