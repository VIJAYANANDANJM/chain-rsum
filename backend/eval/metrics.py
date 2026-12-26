"""Research-grade evaluation metrics for ChainRsum vs. Rsum and baselines.

Existing answer-quality metrics (preserved verbatim, reported x100):
  - Token F1: ParlAI/SQuAD-style unigram multiset F1 after normalisation
    (lowercase, strip ASCII punctuation, remove articles a/an/the).
  - BLEU-1 / BLEU-2: sentence-level, uniform weights over 1..n-grams, brevity
    penalty min(1, exp(1 - r/c)), add-0.1 smoothing for zero n-gram matches.
    (If a prediction has only 1 token, BLEU-2's bigram denominator floors at 1
    and applies 0.1/1 smoothing — preserved from the original implementation.)

Additional metrics (return None / N/A when required ground truth is missing or
a denominator is zero — never fabricated or coerced to zero):
  - Retrieval ranking: Recall@K, MRR, NDCG@K (binary or graded relevance).
  - Memory factual reliability: Factual Precision, Factual Recall, Factual F1
    (distinct from Token F1; requires ground-truth factual annotations).
  - Answer reliability: Hallucination Rate (% unsupported factual claims; a
    claim supported by EITHER retrieved memory OR original conversation is NOT
    classified as hallucinated).
  - Memory update reliability: Knowledge Update Accuracy (% correctly updated
    facts in final stored memory, with breakdown by update type).
"""
from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Mapping, Sequence

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)
DEFAULT_KS: tuple[int, ...] = (1, 3, 5, 10)
UPDATE_TYPES: tuple[str, ...] = ("new", "updated", "contradictory", "superseded", "unchanged")


# ------------------------------------------------------------ normalization
def normalize(text: str) -> list[str]:
    t = (text or "").lower().translate(_PUNCT)
    t = _ARTICLES.sub(" ", t)
    return t.split()


# -------------------------------------------------- answer quality (existing)
def f1(pred: str, ref: str) -> float:
    p, r = normalize(pred), normalize(ref)
    if not p or not r:
        return float(p == r)
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(r)
    return 2 * prec * rec / (prec + rec)


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu(pred: str, ref: str, n: int) -> float:
    p, r = (pred or "").lower().split(), (ref or "").lower().split()
    p = [w.strip(string.punctuation) for w in p if w.strip(string.punctuation)]
    r = [w.strip(string.punctuation) for w in r if w.strip(string.punctuation)]
    if not p or not r:
        return 0.0
    log_prec = 0.0
    for k in range(1, n + 1):
        pn, rn = _ngrams(p, k), _ngrams(r, k)
        total = max(sum(pn.values()), 1)
        match = sum((pn & rn).values())
        log_prec += math.log(match / total if match else 0.1 / total)
    bp = 1.0 if len(p) > len(r) else math.exp(1 - len(r) / len(p))
    return bp * math.exp(log_prec / n)


def score_pairs(preds: Sequence[str | None], refs: Sequence[str | None]) -> dict:
    """Mean Token F1, BLEU-1/2 (x100) and descriptive word counts over aligned pairs.

    Pairs where `ref` is None (missing reference) are excluded from quality scores
    so missing annotations are never scored as zero; a None prediction paired with
    a present reference is treated as an empty reply ("").
    """
    valid = [("" if p is None else p, r) for p, r in zip(preds, refs) if r is not None]
    if not valid:
        return {"n": 0}
    n = len(valid)
    ps = [p for p, _ in valid]
    rs = [r for _, r in valid]
    return {
        "n": n,
        "f1": 100.0 * sum(f1(p, r) for p, r in valid) / n,
        "bleu1": 100.0 * sum(bleu(p, r, 1) for p, r in valid) / n,
        "bleu2": 100.0 * sum(bleu(p, r, 2) for p, r in valid) / n,
        "avg_pred_words": sum(len(p.split()) for p in ps) / n,
        "avg_ref_words": sum(len(r.split()) for r in rs) / n,
    }


# --------------------------------------------------------- retrieval quality
def _dedupe_ranked(retrieved: Sequence[str]) -> list[str]:
    """Deduplicate ranked IDs while keeping each item's highest (first) rank."""
    seen: set[str] = set()
    out: list[str] = []
    for item in retrieved:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _as_rel_map(relevant: Mapping[str, float] | Sequence[str] | set[str]) -> dict[str, float]:
    """Normalize binary sets/lists or graded dicts into {item_id: relevance >= 0}."""
    if isinstance(relevant, Mapping):
        out: dict[str, float] = {}
        for k, v in relevant.items():
            val = float(v)
            if val < 0:
                raise ValueError(f"relevance grade must be >= 0 for {k!r}, got {val}")
            out[str(k)] = val
        return out
    return {str(k): 1.0 for k in relevant}


def recall_at_k(
    retrieved: Sequence[str],
    relevant: Mapping[str, float] | Sequence[str] | set[str],
    k: int,
) -> float | None:
    """Recall@K = |relevant items in top K| / |total relevant items| (0..1).

    Items with relevance grade > 0 count as relevant. Returns None when there
    are no ground-truth relevant items (zero denominator).
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    rel_map = _as_rel_map(relevant)
    rel_ids = {item for item, grade in rel_map.items() if grade > 0}
    if not rel_ids:
        return None
    top_k = _dedupe_ranked(retrieved)[:k]
    hits = sum(1 for item in top_k if item in rel_ids)
    return hits / len(rel_ids)


def reciprocal_rank(
    retrieved: Sequence[str],
    relevant: Mapping[str, float] | Sequence[str] | set[str],
) -> float | None:
    """Reciprocal Rank = 1 / rank(first relevant item), or 0.0 if none found.

    Returns None when there are no ground-truth relevant items.
    """
    rel_map = _as_rel_map(relevant)
    rel_ids = {item for item, grade in rel_map.items() if grade > 0}
    if not rel_ids:
        return None
    for rank, item in enumerate(_dedupe_ranked(retrieved), start=1):
        if item in rel_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved: Sequence[str],
    relevant: Mapping[str, float] | Sequence[str] | set[str],
    k: int,
) -> float | None:
    """NDCG@K = DCG@K / IDCG@K with DCG@K = sum((2^rel_i - 1) / log2(i + 1)).

    Supports graded relevance dicts and binary lists/sets. Returns None when
    IDCG@K == 0 (no positive-relevance ground-truth items).
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    rel_map = _as_rel_map(relevant)
    ideal_grades = sorted((g for g in rel_map.values() if g > 0), reverse=True)[:k]
    if not ideal_grades:
        return None
    idcg = sum((2.0 ** g - 1.0) / math.log2(i + 1) for i, g in enumerate(ideal_grades, start=1))
    if idcg == 0.0:
        return None
    top_k = _dedupe_ranked(retrieved)[:k]
    dcg = sum(
        (2.0 ** rel_map.get(item, 0.0) - 1.0) / math.log2(i + 1)
        for i, item in enumerate(top_k, start=1)
        if rel_map.get(item, 0.0) > 0
    )
    return dcg / idcg


def score_retrieval(
    ranked_lists: Sequence[Sequence[str]],
    relevance_list: Sequence[Mapping[str, float] | Sequence[str] | set[str]],
    ks: Sequence[int] = DEFAULT_KS,
) -> dict:
    """Aggregate Recall@K, MRR, and NDCG@K across queries (0..1 scale; None if n=0)."""
    ks_clean = tuple(sorted({int(k) for k in ks if int(k) > 0}))
    rr_vals: list[float] = []
    rec_vals: dict[int, list[float]] = {k: [] for k in ks_clean}
    ndcg_vals: dict[int, list[float]] = {k: [] for k in ks_clean}

    for retrieved, rel in zip(ranked_lists, relevance_list):
        rr = reciprocal_rank(retrieved, rel)
        if rr is not None:
            rr_vals.append(rr)
        for k in ks_clean:
            rv = recall_at_k(retrieved, rel, k)
            if rv is not None:
                rec_vals[k].append(rv)
            nv = ndcg_at_k(retrieved, rel, k)
            if nv is not None:
                ndcg_vals[k].append(nv)

    return {
        "n": len(rr_vals),
        "mrr": (sum(rr_vals) / len(rr_vals)) if rr_vals else None,
        "recall_at_k": {
            str(k): (sum(vs) / len(vs)) if vs else None for k, vs in rec_vals.items()
        },
        "ndcg_at_k": {
            str(k): (sum(vs) / len(vs)) if vs else None for k, vs in ndcg_vals.items()
        },
    }


# -------------------------------------------- factual memory reliability (F1)
def factual_scores(
    stored_verdicts: Sequence[Mapping],
    gold_facts: Sequence[Mapping],
) -> dict:
    """Compute Factual Precision, Recall, and F1 (0..100 scale) from labeled facts.

    This is NOT Token F1. Each entry in `stored_verdicts` represents one atomic
    fact in the engine's final stored memory:
        {"fact": str, "correct": bool, "gold_id": str | None}
    Each entry in `gold_facts` represents one ground-truth relevant fact:
        {"id": str, "text": str, "retained": bool | None}

    Retention counting avoids double-counting: if `gold_id` labels are provided
    on correct stored facts, distinct matched `gold_id`s are counted (filtered to
    valid ids in `gold_facts`); otherwise, explicit `retained=True` flags on
    `gold_facts` are used.
    """
    total_stored = len(stored_verdicts)
    total_gold = len(gold_facts)
    correct_stored = sum(1 for v in stored_verdicts if bool(v.get("correct")))

    gold_ids = {str(g["id"]) for g in gold_facts if "id" in g}
    has_gold_id_links = any(v.get("gold_id") is not None for v in stored_verdicts)
    if has_gold_id_links and gold_ids:
        matched_ids = {
            str(v["gold_id"])
            for v in stored_verdicts
            if bool(v.get("correct")) and v.get("gold_id") is not None and str(v["gold_id"]) in gold_ids
        }
        retained = len(matched_ids)
    else:
        retained = sum(1 for g in gold_facts if bool(g.get("retained")))

    precision = (100.0 * correct_stored / total_stored) if total_stored > 0 else None
    recall = (100.0 * retained / total_gold) if total_gold > 0 else None
    if precision is not None and recall is not None:
        f1_fact = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    else:
        f1_fact = None

    return {
        "correct_stored": correct_stored,
        "total_stored": total_stored,
        "retained_gold": retained,
        "total_gold": total_gold,
        "precision": precision,
        "recall": recall,
        "f1": f1_fact,
    }


def factual_scores_exact_claims(stored_claims: Sequence[str], gold_claims: Sequence[str]) -> dict:
    """Deterministic exact-normalised atomic-claim Factual P/R/F1 (for canonical lists only).

    Uses `normalize()` per atomic claim (not bag-of-words across paragraphs).
    Never apply this directly to free-form multi-sentence summaries.
    """
    stored_norm = [" ".join(normalize(c)) for c in stored_claims if normalize(c)]
    gold_norm = [" ".join(normalize(c)) for c in gold_claims if normalize(c)]
    gold_set = set(gold_norm)
    stored_verdicts = [
        {"fact": c, "correct": c in gold_set, "gold_id": c if c in gold_set else None}
        for c in stored_norm
    ]
    gold_entries = [{"id": c, "text": c} for c in gold_set]
    return factual_scores(stored_verdicts, gold_entries)


# -------------------------------------------- answer reliability (Hallucination)
def is_claim_unsupported(claim: Mapping) -> bool:
    """A claim is hallucinated only if supported by NEITHER memory NOR conversation."""
    mem_ok = bool(claim.get("supported_by_memory", False))
    conv_ok = bool(claim.get("supported_by_conversation", False))
    return not (mem_ok or conv_ok)


def hallucination_rate(claims: Sequence[Mapping]) -> dict:
    """Hallucination Rate (%) = unsupported claims / total factual claims * 100.

    Returns rate=None when `claims` is empty (zero denominator).
    """
    total = len(claims)
    if total == 0:
        return {"unsupported": 0, "total_claims": 0, "rate": None}
    unsupported = sum(1 for c in claims if is_claim_unsupported(c))
    return {
        "unsupported": unsupported,
        "total_claims": total,
        "rate": 100.0 * unsupported / total,
    }


# ---------------------------------------- memory updating (Knowledge Update Acc)
def knowledge_update_accuracy(updates: Sequence[Mapping]) -> dict:
    """Knowledge Update Accuracy (%) = correctly updated facts / total facts * 100.

    Each item: {"fact_id": str, "update_type": new|updated|contradictory|superseded|unchanged,
                "correct": bool, ...}.
    Returns accuracy=None when `updates` is empty.
    """
    total = len(updates)
    if total == 0:
        return {"correct": 0, "total": 0, "accuracy": None, "by_type": {}}
    correct = sum(1 for u in updates if bool(u.get("correct")))
    by_type: dict[str, dict] = {}
    for ut in UPDATE_TYPES:
        subset = [u for u in updates if str(u.get("update_type", "")).lower() == ut]
        if subset:
            c = sum(1 for u in subset if bool(u.get("correct")))
            by_type[ut] = {"correct": c, "total": len(subset), "accuracy": 100.0 * c / len(subset)}
    other = [u for u in updates if str(u.get("update_type", "")).lower() not in UPDATE_TYPES]
    if other:
        c = sum(1 for u in other if bool(u.get("correct")))
        by_type["other"] = {"correct": c, "total": len(other), "accuracy": 100.0 * c / len(other)}
    return {
        "correct": correct,
        "total": total,
        "accuracy": 100.0 * correct / total,
        "by_type": by_type,
    }


# ----------------------------------------- semantic similarity (BERTScore)
def bertscore_available() -> bool:
    """Return True if the optional `bert-score` package is importable."""
    try:
        import bert_score  # noqa: F401
        return True
    except ImportError:
        return False


def score_bertscore(
    preds: Sequence[str | None],
    refs: Sequence[str | None],
    *,
    lang: str = "en",
    model_type: str | None = None,
    scorer=None,
) -> dict:
    """Optional BERTScore P/R/F1 (scaled x100 to match Token F1 and BLEU).

    Gracefully returns `available=False` with N/A (`None`) values if `bert-score`
    is not installed. Pairs with `ref is None` are excluded and receive `None`
    in the aligned per-sample lists. `scorer` allows offline unit-test injection.
    """
    if len(preds) != len(refs):
        raise ValueError(f"preds and refs differ in length ({len(preds)} vs {len(refs)})")
    valid_idx = [i for i, r in enumerate(refs) if r is not None]
    n_total = len(preds)
    empty_list: list[float | None] = [None] * n_total
    if not valid_idx:
        return {
            "available": scorer is not None or bertscore_available(),
            "n": 0,
            "model_type": model_type,
            "mean_precision": None,
            "mean_recall": None,
            "mean_f1": None,
            "precision": empty_list,
            "recall": list(empty_list),
            "f1": list(empty_list),
            "na_reason": "no reference answers available",
        }

    if scorer is None:
        try:
            from bert_score import score as _bs_score
        except ImportError:
            return {
                "available": False,
                "n": 0,
                "model_type": model_type,
                "mean_precision": None,
                "mean_recall": None,
                "mean_f1": None,
                "precision": empty_list,
                "recall": list(empty_list),
                "f1": list(empty_list),
                "na_reason": "bert-score package not installed",
            }
        kw: dict = {"lang": lang, "verbose": False}
        if model_type:
            kw["model_type"] = model_type
        scorer = lambda ps, rs: _bs_score(ps, rs, **kw)  # noqa: E731

    ps = ["" if preds[i] is None else str(preds[i]) for i in valid_idx]
    rs = [str(refs[i]) for i in valid_idx]
    p_t, r_t, f_t = scorer(ps, rs)
    p_vals = [float(x) * 100.0 for x in (p_t.tolist() if hasattr(p_t, "tolist") else p_t)]
    r_vals = [float(x) * 100.0 for x in (r_t.tolist() if hasattr(r_t, "tolist") else r_t)]
    f_vals = [float(x) * 100.0 for x in (f_t.tolist() if hasattr(f_t, "tolist") else f_t)]

    aligned_p: list[float | None] = [None] * n_total
    aligned_r: list[float | None] = [None] * n_total
    aligned_f: list[float | None] = [None] * n_total
    for idx, pv, rv, fv in zip(valid_idx, p_vals, r_vals, f_vals):
        aligned_p[idx] = pv
        aligned_r[idx] = rv
        aligned_f[idx] = fv

    nv = len(valid_idx)
    return {
        "available": True,
        "n": nv,
        "model_type": model_type or "default",
        "mean_precision": sum(p_vals) / nv,
        "mean_recall": sum(r_vals) / nv,
        "mean_f1": sum(f_vals) / nv,
        "precision": aligned_p,
        "recall": aligned_r,
        "f1": aligned_f,
        "na_reason": None,
    }
