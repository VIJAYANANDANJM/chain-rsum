import inspect

from .base import NOT_MENTIONED, DialogueSample, Target
from .carecall import load_carecall
from .locomo import build_locomo_annotations, load_locomo
from .msc import load_msc
from .probes import build_probes_annotations, load_probes

LOADERS = {"msc": load_msc, "carecall": load_carecall, "locomo": load_locomo, "probes": load_probes}


def load_dataset(name: str, session: int = 5, n: int | None = None, **kwargs) -> list[DialogueSample]:
    try:
        fn = LOADERS[name]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; available: {sorted(LOADERS)}") from None
    sig = inspect.signature(fn)
    extra = {k: v for k, v in kwargs.items() if v is not None and k in sig.parameters}
    return fn(session=session, n=n, **extra)


__all__ = [
    "NOT_MENTIONED", "DialogueSample", "Target", "load_msc", "load_carecall", "load_locomo",
    "load_probes", "build_locomo_annotations", "build_probes_annotations", "load_dataset", "LOADERS",
]
