"""ChainRsum hyperparameters (spec §8.2) and read-path ablation variants (spec §9.4)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class ChainRsumConfig:
    # ---- write side ------------------------------------------------------
    # Category-merge threshold. Spec starts at 0.5, but gemini-embedding-001 scores are
    # compressed: calibration (scripts/calibrate_gamma.py, 2026-12-01) gave 50% pair
    # accuracy at 0.5 vs 88% at 0.64. Re-tune with the γ sweep in Phase 6.
    gamma: float = 0.64
    K: int = 6                  # per-chain sentence cap for P_m

    # Write-side prompt grounding toggle (design update D3, 2026-12-02).
    grounded_pm: bool = True

    # ---- dynamic hierarchical categories (design update D4, Phase 4d) -----
    hierarchy: bool = True      # False = flat categories (variant V9-FLAT)
    max_depth: int = 3          # Health › Diabetes › Medication
    split_cooldown: int = 2     # versions to wait after a split check before asking again
    split_min_words: int = 90   # also "full" at this many words (models pack facts into long sentences)
    merge_sim: float = 0.85     # merge two sibling subtopics only if this similar…
    merge_max_sentences: int = 2  # …and both are this small
    # ---- read side (defaults = full ChainRsum, variant V9) ----------------
    # mode: "search"          select categories -> anchor -> expand/sufficiency loop
    #       "newest_selected" select categories -> newest node of each (no loop)   [V4]
    #       "latest_all"      newest node of every chain, no selection             [V1]
    #       "all_nodes"       every node of every chain, no selection              [V2]
    mode: str = "search"
    # Starting context per selected chain (design update D2, 2026-12-02):
    #   top-k versions by cosine similarity to the query  ∪  the newest version.
    # The spec's original is k=1 without the newest version (variant V9-SPEC); with it,
    # an outdated version could win on similarity and the judge accepted it.
    anchors_per_chain: int = 2  # k
    include_newest: bool = True
    expand: str = "both"        # "none" [V6] | "older" (one direction) [V7] | "both"
    sufficiency: bool = True    # False -> stop at fixed_k nodes instead of P_suf [V11]
    # Total node budget for V11. Under D2 (anchors_per_chain=2, include_newest=True),
    # selecting >=2 categories already yields 4-6 start nodes, so benchmark runs should
    # override --fixed-k to match V9's average retrieved node count.
    fixed_k: int = 4
    shared_fallback: bool = True  # jump via shared_with when chains are exhausted [V9 vs V8]
    dedupe: bool = True         # remove repeated sentences across retrieved nodes [V10]
    t_max: int = 6              # max expansion steps per query

    # ---- semantic improvements (Review 2) -------------------------------
    shared_link_sim: float = 0.78      # cosine threshold for cross-category shared_with links (<=0 disables)
    sel_fallback_sim: float = 0.72     # P_sel cosine rescue threshold when LLM returns [] (<=0 disables)
    sel_fallback_k: int = 2            # max categories rescued by cosine safety net
    semantic_dedupe_sim: float = 0.88  # sentence cosine threshold for semantic dedupe (<=0 disables)

    # ---- distilled local judge routing (Review 3) -----------------------
    local_judge: bool = False          # use distilled local judge from judge_log when artifact exists
    local_judge_conf: float = 0.55     # min confidence |2p - 1| before escalating uncertain calls to LLM
    local_judge_path: str = ""         # optional path override (empty = Settings.distilled_judge_path)

    def to_dict(self) -> dict:
        return asdict(self)


FULL = ChainRsumConfig()

# Priority variants from the build plan (V0 = RsumEngine, not a ChainRsum config).
VARIANTS: dict[str, ChainRsumConfig] = {
    "V1": replace(FULL, mode="latest_all"),
    "V2": replace(FULL, mode="all_nodes"),
    "V4": replace(FULL, mode="newest_selected"),
    # V6: starting context only (top-k ∪ newest), no reflective loop ("fixed context")
    "V6": replace(FULL, expand="none", sufficiency=False, shared_fallback=False),
    "V7": replace(FULL, expand="older", shared_fallback=False),
    "V8": replace(FULL, shared_fallback=False),
    "V9": FULL,
    "V10": replace(FULL, dedupe=False),
    "V10-EXACT": replace(FULL, semantic_dedupe_sim=0.0),
    "V11": replace(FULL, sufficiency=False),
    # The spec's original read start: single similarity anchor, no newest version.
    "V9-SPEC": replace(FULL, anchors_per_chain=1, include_newest=False),
    # Flat categories (no split/merge): isolates the effect of the hierarchy (D4).
    "V9-FLAT": replace(FULL, hierarchy=False),
    # Distilled local judge trained from judge_log (Review 3): confidence-gated vs 100% local.
    "V9-LOCAL": replace(FULL, local_judge=True, local_judge_conf=0.55),
    "V9-LOCAL-PURE": replace(FULL, local_judge=True, local_judge_conf=0.0),
}


def variant(name: str | None) -> ChainRsumConfig:
    if not name:
        return FULL
    try:
        return VARIANTS[name.upper()]
    except KeyError:
        raise ValueError(f"unknown variant {name!r}; available: {sorted(VARIANTS)}") from None
