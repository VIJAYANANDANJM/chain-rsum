from .base import DialogueSample, Target
from .carecall import load_carecall
from .msc import load_msc

LOADERS = {"msc": load_msc, "carecall": load_carecall}


def load_dataset(name: str, session: int = 5, n: int | None = None) -> list[DialogueSample]:
    try:
        return LOADERS[name](session=session, n=n)
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; available: {sorted(LOADERS)}") from None


__all__ = [
    "DialogueSample", "Target", "load_msc", "load_carecall", "load_dataset", "LOADERS",
]
