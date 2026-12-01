"""ChainRsum hyperparameters (spec §8.2). Read-path ablation flags are added in Phase 3."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ChainRsumConfig:
    # Category-merge threshold. Spec starts at 0.5, but gemini-embedding-001 scores are
    # compressed: calibration (scripts/calibrate_gamma.py, 2026-12-01) gave 50% pair
    # accuracy at 0.5 vs 88% at 0.64. Re-tune with the γ sweep in Phase 6.
    gamma: float = 0.64
    K: int = 6                 # per-chain sentence cap for P_m
    t_max: int = 6             # max expansion steps per query (Phase 3)
    anchors_per_chain: int = 1  # Phase 3

    def to_dict(self) -> dict:
        return asdict(self)
