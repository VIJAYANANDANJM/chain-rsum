"""Automatic response metrics: unigram F1 and BLEU-1/2 (reported x100, as in Rsum).

- F1: ParlAI/SQuAD-style token F1 after normalisation (lowercase, strip punctuation
  and articles a/an/the).
- BLEU-n: sentence-level, uniform weights over 1..n-grams, standard brevity penalty,
  add-epsilon smoothing for zero higher-order matches; averaged over responses.
BERTScore needs torch and is added in Phase 5 (eval harness).
"""
from __future__ import annotations

import math
import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize(text: str) -> list[str]:
    t = text.lower().translate(_PUNCT)
    t = _ARTICLES.sub(" ", t)
    return t.split()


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
    p, r = pred.lower().split(), ref.lower().split()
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


def score_pairs(preds: list[str], refs: list[str]) -> dict:
    """Mean metrics over aligned (prediction, reference) pairs, x100."""
    if not preds:
        return {"n": 0}
    n = len(preds)
    return {
        "n": n,
        "f1": 100 * sum(f1(p, r) for p, r in zip(preds, refs)) / n,
        "bleu1": 100 * sum(bleu(p, r, 1) for p, r in zip(preds, refs)) / n,
        "bleu2": 100 * sum(bleu(p, r, 2) for p, r in zip(preds, refs)) / n,
        "avg_pred_words": sum(len(p.split()) for p in preds) / n,
        "avg_ref_words": sum(len(r.split()) for r in refs) / n,
    }
