from .base import MemoryEngine, Reply, Retrieval
from .baselines import BM25Engine, ContextOnlyEngine, FlatRAGEngine
from .chainrsum import ChainRsumEngine
from .rsum import RsumEngine
from ..pipeline.config import variant

ENGINES = {
    RsumEngine.name: RsumEngine,
    ContextOnlyEngine.name: ContextOnlyEngine,
    ChainRsumEngine.name: ChainRsumEngine,
    BM25Engine.name: BM25Engine,
    FlatRAGEngine.name: FlatRAGEngine,
}

_TOPK_ENGINES = {BM25Engine.name, FlatRAGEngine.name}


def parse_engine_name(spec: str) -> tuple[str, str | None]:
    """'chainrsum:V4' -> ('chainrsum', 'V4'); 'bm25:5' -> ('bm25', '5'); 'flat_rag:3' -> ('flat_rag', '3')."""
    name, _, var = spec.partition(":")
    if name not in ENGINES:
        raise ValueError(f"unknown engine {name!r}; available: {sorted(ENGINES)}")
    if var and name in _TOPK_ENGINES:
        if not var.isdigit() or int(var) < 1:
            raise ValueError(f"{name} takes a number of utterances, e.g. {name}:5 (got {var!r})")
        return name, var
    if var and name != ChainRsumEngine.name:
        raise ValueError(f"engine {name!r} has no variants")
    if var:
        variant(var)  # raises ValueError for unknown variants
    return name, var or None


def make_engine(spec: str, llm, **kw) -> MemoryEngine:
    name, var = parse_engine_name(spec)
    if var and name in _TOPK_ENGINES:
        kw["k"] = int(var)
    elif var:
        kw["variant"] = var
    return ENGINES[name](llm, **kw)


__all__ = [
    "MemoryEngine", "Reply", "Retrieval", "RsumEngine", "ContextOnlyEngine",
    "BM25Engine", "FlatRAGEngine", "ChainRsumEngine", "ENGINES", "make_engine", "parse_engine_name",
]
