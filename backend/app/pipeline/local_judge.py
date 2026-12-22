"""Distilled local judge trained from logged `judge_log` decisions (Review 3).

Replaces or confidence-gates remote LLM calls for P_sel, P_suf, and P_nbr at read time:
  - Extracts labelled training tuples directly from SQLite `judge_log` (parse_ok=1 rows).
  - Computes compact, interpretable semantic + lexical + structural feature vectors
    using pure stdlib + NumPy (and the configured embedder when available).
  - Fits L2-regularized logistic regression heads with feature standardization and
    reports held-out (or in-sample when tiny) agreement with the teacher LLM.
  - Supports confidence gating: when certainty |2p - 1| >= `conf_threshold`, returns a
    decision locally in <1 ms; otherwise returns None so the caller escalates to the
    remote LLM judge (which in turn keeps enriching `judge_log`).
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from ..db import Database
from ..llm.base import cosine
from ..memory.models import Category, Node

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the i you me my your we our they he she it its this that these those "
    "is are was were be been am do does did have has had will would can could "
    "should to of in on at for with by from about and or but so what when "
    "where how who which".split()
)
_PAST_CUE_RE = re.compile(
    r"\b(before|previous|previously|earlier|used to|first|prior|old|past|"
    r"formerly|last year|originally|initially|was my|were you|had i|did i)\b",
    re.IGNORECASE,
)
_PAST_TEXT_RE = re.compile(
    r"\b(previously|formerly|used to|before|earlier|originally|switched|changed|"
    r"left|retired|promoted|moved from)\b",
    re.IGNORECASE,
)
_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|ok|okay|bye|good morning|good evening|"
    r"how are you|what is \d+\s*[+\-*/]\s*\d+)\b",
    re.IGNORECASE,
)


def _content_tokens(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall((text or "").lower()) if w not in _STOP]


def _char_trigram_cos(a: str, b: str) -> float:
    sa, sb = re.sub(r"\s+", " ", (a or "").lower().strip()), re.sub(r"\s+", " ", (b or "").lower().strip())
    if len(sa) < 3 or len(sb) < 3:
        return 1.0 if sa and sa == sb else 0.0
    ca = Counter(sa[i : i + 3] for i in range(len(sa) - 2))
    cb = Counter(sb[i : i + 3] for i in range(len(sb) - 2))
    common = set(ca) & set(cb)
    if not common:
        return 0.0
    dot = sum(ca[k] * cb[k] for k in common)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return float(dot / (na * nb)) if (na > 0 and nb > 0) else 0.0


def _past_cue(query: str) -> float:
    return 1.0 if _PAST_CUE_RE.search(query or "") else 0.0


def _is_chitchat(query: str) -> float:
    q = (query or "").strip()
    if not q:
        return 1.0
    if _GREETING_RE.search(q) and len(_content_tokens(q)) <= 4:
        return 1.0
    return 1.0 if not _content_tokens(q) else 0.0


# ----------------------------------------------------------- prompt parsing
_CAT_LINE_RE = re.compile(r"^- ([^:\n]+):\s*(.*)$", re.M)
_NODE_RE = re.compile(r"(\[[^\]]+\])\s*(.+?)(?=\n\[[^\]]+\]|\Z)", re.S)


def _strip_role_prefix(prompt: str) -> str:
    return re.sub(r"^\[(?:user|system|assistant)\]\s*\n?", "", prompt or "", count=1).strip()


def _parse_sel_prompt(prompt: str, inputs: dict) -> tuple[str, list[tuple[str, str]]]:
    clean = _strip_role_prefix(prompt)
    query = str(inputs.get("query") or "")
    cats_raw: list[tuple[str, str]] = []
    if "[Categories]" in clean and "[User message]" in clean:
        cat_block = clean.split("[Categories]", 1)[1].split("[User message]", 1)[0]
        for m in _CAT_LINE_RE.finditer(cat_block):
            cats_raw.append((m.group(1).strip(), m.group(2).strip()))
        if not query:
            query = clean.split("[User message]", 1)[1].split("\nOutput:", 1)[0].strip()
    if not cats_raw:
        cats_raw = [(str(c), str(c)) for c in (inputs.get("categories") or [])]
    return query, cats_raw


def _parse_nodes_block(block: str) -> list[str]:
    text = (block or "").strip()
    if not text or text == "(empty)":
        return []
    matches = _NODE_RE.findall(text)
    if matches:
        return [body.strip() for _, body in matches if body.strip()]
    return [line.strip() for line in text.splitlines() if line.strip()]


def _parse_suf_prompt(prompt: str, inputs: dict) -> tuple[str, list[str]]:
    clean = _strip_role_prefix(prompt)
    query = str(inputs.get("query") or "")
    mem_nodes: list[str] = []
    if "[Memory, in chronological order]" in clean and "[User message]" in clean:
        mem_block = clean.split("[Memory, in chronological order]", 1)[1].split("[User message]", 1)[0]
        mem_nodes = _parse_nodes_block(mem_block)
        if not query:
            query = clean.split("[User message]", 1)[1].strip()
    return query, mem_nodes


def _parse_nbr_prompt(prompt: str, inputs: dict) -> tuple[str, list[str], str]:
    clean = _strip_role_prefix(prompt)
    query = str(inputs.get("query") or "")
    mem_nodes: list[str] = []
    cand_text = ""
    if "[Current memory]" in clean and "[Candidate node]" in clean and "[User message]" in clean:
        mem_block = clean.split("[Current memory]", 1)[1].split("[Candidate node]", 1)[0]
        cand_block = clean.split("[Candidate node]", 1)[1].split("[User message]", 1)[0]
        mem_nodes = _parse_nodes_block(mem_block)
        cand_list = _parse_nodes_block(cand_block)
        cand_text = " ".join(cand_list) if cand_list else cand_block.strip()
        if not query:
            query = clean.split("[User message]", 1)[1].strip()
    return query, mem_nodes, cand_text


# ----------------------------------------------------------- featurization
def _safe_cos(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    return cosine(a, b)


def featurize_sel(
    query: str,
    cat_name: str,
    cat_desc: str,
    *,
    q_vec: np.ndarray | None = None,
    cat_vec: np.ndarray | None = None,
) -> np.ndarray:
    cat_full = f"{cat_name}: {cat_desc}" if cat_desc else cat_name
    qt = set(_content_tokens(query))
    ct = set(_content_tokens(cat_full))
    leaf_tokens = set(_content_tokens(cat_name.split(" › ")[-1]))
    union = len(qt | ct)
    jacc = (len(qt & ct) / union) if union else 0.0
    q_rec = (len(qt & ct) / len(qt)) if qt else 0.0
    leaf_hit = (len(qt & leaf_tokens) / len(leaf_tokens)) if leaf_tokens else 0.0
    emb_cos = _safe_cos(q_vec, cat_vec) if (q_vec is not None and cat_vec is not None) else _char_trigram_cos(query, cat_full)
    return np.asarray([
        emb_cos,
        jacc,
        q_rec,
        _char_trigram_cos(query, cat_full),
        leaf_hit,
        min(len(qt), 30) / 30.0,
        _is_chitchat(query),
    ], dtype=np.float64)


def featurize_suf(
    query: str,
    mem_texts: Sequence[str],
    *,
    q_vec: np.ndarray | None = None,
    mem_vecs: Sequence[np.ndarray | None] | None = None,
) -> np.ndarray:
    qt = set(_content_tokens(query))
    combined = " ".join(mem_texts)
    mt = set(_content_tokens(combined))
    q_cov = (len(qt & mt) / len(qt)) if qt else 1.0
    tri_scores = [_char_trigram_cos(query, t) for t in mem_texts] if mem_texts else [0.0]
    if q_vec is not None and mem_vecs:
        cos_scores = [_safe_cos(q_vec, v) for v in mem_vecs if v is not None] or tri_scores
    else:
        cos_scores = tri_scores
    past_q = _past_cue(query)
    past_in_mem = 1.0 if _PAST_TEXT_RE.search(combined) else 0.0
    n_nodes = len(mem_texts)
    total_words = sum(len((t or "").split()) for t in mem_texts)
    return np.asarray([
        max(cos_scores),
        sum(cos_scores) / max(1, len(cos_scores)),
        q_cov,
        past_q,
        1.0 if (past_q > 0 and n_nodes <= 1 and past_in_mem == 0.0) else 0.0,
        min(n_nodes, 6) / 6.0,
        min(total_words, 200) / 200.0,
        max(tri_scores),
    ], dtype=np.float64)


def featurize_nbr(
    query: str,
    mem_texts: Sequence[str],
    cand_text: str,
    *,
    q_vec: np.ndarray | None = None,
    mem_vecs: Sequence[np.ndarray | None] | None = None,
    cand_vec: np.ndarray | None = None,
) -> np.ndarray:
    qt = set(_content_tokens(query))
    mt = set(_content_tokens(" ".join(mem_texts)))
    ct = set(_content_tokens(cand_text))
    uncovered_q = qt - mt
    novel_q_gain = (len(uncovered_q & ct) / len(uncovered_q)) if uncovered_q else 0.0
    novel_info = (len(ct - mt) / len(ct)) if ct else 0.0
    tri_cand = _char_trigram_cos(query, cand_text)
    if q_vec is not None and cand_vec is not None:
        cand_cos = _safe_cos(q_vec, cand_vec)
        mem_cos = max([_safe_cos(q_vec, v) for v in (mem_vecs or []) if v is not None], default=0.0)
    else:
        cand_cos = tri_cand
        mem_cos = max([_char_trigram_cos(query, t) for t in mem_texts], default=0.0)
    past_cand = 1.0 if (_past_cue(query) > 0 and _PAST_TEXT_RE.search(cand_text or "")) else 0.0
    return np.asarray([
        cand_cos,
        cand_cos - mem_cos,
        novel_q_gain,
        novel_info,
        past_cand,
        tri_cand,
        min(len((cand_text or "").split()), 80) / 80.0,
    ], dtype=np.float64)


# ----------------------------------------------------------- model & fitting
def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


@dataclass
class LogisticHead:
    weights: list[float]
    bias: float
    mean: list[float]
    std: list[float]
    constant_prob: float | None = None
    metrics: dict | None = None

    def predict_prob(self, x: np.ndarray) -> float:
        if self.constant_prob is not None:
            return float(self.constant_prob)
        m = np.asarray(self.mean, dtype=np.float64)
        s = np.asarray(self.std, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        xn = (np.asarray(x, dtype=np.float64) - m) / s
        return float(_sigmoid(np.dot(xn, w) + self.bias))

    def to_dict(self) -> dict:
        return {
            "weights": [float(v) for v in self.weights],
            "bias": float(self.bias),
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
            "constant_prob": self.constant_prob,
            "metrics": self.metrics or {},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticHead":
        return cls(
            weights=[float(v) for v in d["weights"]],
            bias=float(d["bias"]),
            mean=[float(v) for v in d["mean"]],
            std=[float(v) for v in d["std"]],
            constant_prob=d.get("constant_prob"),
            metrics=d.get("metrics"),
        )


def _eval_preds(probs: np.ndarray, y: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(np.float64)
    acc = float(np.mean(preds == y)) if len(y) else 0.0
    tp = float(np.sum((preds == 1.0) & (y == 1.0)))
    fp = float(np.sum((preds == 1.0) & (y == 0.0)))
    fn = float(np.sum((preds == 0.0) & (y == 1.0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_val = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    brier = float(np.mean((probs - y) ** 2)) if len(y) else 0.0
    return {
        "accuracy": round(100.0 * acc, 2),
        "f1": round(100.0 * f1_val, 2),
        "brier": round(brier, 4),
    }


def _fit_logistic_core(X: np.ndarray, y: np.ndarray, l2: float = 0.5, steps: int = 300) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float | None]:
    n, d = X.shape
    mean = X.mean(axis=0)
    std = np.where(X.std(axis=0) < 1e-6, 1.0, X.std(axis=0))
    pos = float(np.sum(y == 1.0))
    if pos == 0.0 or pos == float(n):
        return np.zeros(d, dtype=np.float64), 0.0, mean, std, (1.0 if pos > 0 else 0.0)

    Xn = (X - mean) / std
    w = np.zeros(d, dtype=np.float64)
    b = float(math.log(pos / (n - pos)))
    lr = 0.25
    for _ in range(steps):
        p = _sigmoid(Xn @ w + b)
        err = p - y
        grad_w = (Xn.T @ err) / n + (l2 / n) * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b
    return w, float(b), mean, std, None


def fit_head(X: np.ndarray, y: np.ndarray, *, l2: float = 0.5) -> LogisticHead:
    n = len(y)
    if n == 0:
        raise ValueError("cannot fit empty dataset")
    pos_idx = np.where(y == 1.0)[0]
    neg_idx = np.where(y == 0.0)[0]
    eval_mode = "in_sample"
    eval_probs = None
    eval_y = y

    # Held-out stratified 20% evaluation when enough mixed examples exist.
    if n >= 10 and len(pos_idx) >= 2 and len(neg_idx) >= 2:
        n_val_pos = max(1, len(pos_idx) // 5)
        n_val_neg = max(1, len(neg_idx) // 5)
        val_idx = np.concatenate([pos_idx[-n_val_pos:], neg_idx[-n_val_neg:]])
        val_mask = np.zeros(n, dtype=bool)
        val_mask[val_idx] = True
        X_tr, y_tr = X[~val_mask], y[~val_mask]
        X_va, y_va = X[val_mask], y[val_mask]
        w_v, b_v, m_v, s_v, cp_v = _fit_logistic_core(X_tr, y_tr, l2=l2)
        if cp_v is not None:
            eval_probs = np.full(len(y_va), cp_v, dtype=np.float64)
        else:
            eval_probs = _sigmoid(((X_va - m_v) / s_v) @ w_v + b_v)
        eval_y = y_va
        eval_mode = "holdout"

    w, b, mean, std, const_p = _fit_logistic_core(X, y, l2=l2)
    if eval_probs is None:
        eval_probs = (
            np.full(n, const_p, dtype=np.float64)
            if const_p is not None
            else _sigmoid(((X - mean) / std) @ w + b)
        )
    metrics = _eval_preds(eval_probs, eval_y) | {
        "n_examples": int(n),
        "positives": int(len(pos_idx)),
        "eval_mode": eval_mode,
        "eval_n": int(len(eval_y)),
    }
    return LogisticHead(
        weights=w.tolist(), bias=b, mean=mean.tolist(), std=std.tolist(),
        constant_prob=const_p, metrics=metrics,
    )


# ------------------------------------------------------ log dataset extraction
def extract_examples_from_rows(rows: Iterable[dict]) -> dict[str, list[dict]]:
    """Parse clean `judge_log` rows into binary examples per task (P_sel, P_suf, P_nbr)."""
    out: dict[str, list[dict]] = {"P_sel": [], "P_suf": [], "P_nbr": []}
    for r in rows:
        if not int(r.get("parse_ok", 1)):
            continue
        pname = r.get("prompt_name")
        if pname not in out:
            continue
        try:
            inputs = json.loads(r.get("input_json") or "{}")
            dec = json.loads(r.get("output_json") or "null")
        except json.JSONDecodeError:
            continue

        if pname == "P_sel" and isinstance(dec, list):
            sel = {str(x).strip().lower() for x in dec}
            query, cats = _parse_sel_prompt(r.get("prompt") or "", inputs)
            for cname, cdesc in cats:
                out["P_sel"].append({
                    "query": query,
                    "cat_name": cname,
                    "cat_desc": cdesc,
                    "cat_text": f"{cname}: {cdesc}" if cdesc else cname,
                    "label": 1.0 if cname.strip().lower() in sel else 0.0,
                })
        elif pname == "P_suf" and isinstance(dec, dict) and "sufficient" in dec:
            query, mem_nodes = _parse_suf_prompt(r.get("prompt") or "", inputs)
            out["P_suf"].append({
                "query": query,
                "mem_texts": mem_nodes,
                "label": 1.0 if dec["sufficient"] else 0.0,
            })
        elif pname == "P_nbr" and isinstance(dec, dict) and "add" in dec:
            query, mem_nodes, cand_text = _parse_nbr_prompt(r.get("prompt") or "", inputs)
            out["P_nbr"].append({
                "query": query,
                "mem_texts": mem_nodes,
                "cand_text": cand_text,
                "label": 1.0 if dec["add"] else 0.0,
            })
    return out


def judge_log_counts(db: Database) -> dict[str, int]:
    rows = db.query_all(
        "SELECT prompt_name, COUNT(*) AS n FROM judge_log WHERE parse_ok=1 GROUP BY prompt_name"
    )
    counts = {"P_sel": 0, "P_suf": 0, "P_nbr": 0}
    for r in rows:
        if r["prompt_name"] in counts:
            counts[r["prompt_name"]] = int(r["n"])
    counts["total"] = sum(counts.values())
    return counts


def export_judge_jsonl(db: Database, out_path: Path) -> int:
    """Export parsed `judge_log` decisions to JSONL for external SLM/LoRA distillation."""
    rows = db.query_all(
        "SELECT id, prompt_name, prompt, input_json, output_json, provider, model, run_id, created_at "
        "FROM judge_log WHERE parse_ok=1 ORDER BY id"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            item = {
                "id": r["id"],
                "task": r["prompt_name"],
                "prompt": _strip_role_prefix(r["prompt"]),
                "inputs": json.loads(r["input_json"] or "{}"),
                "output": json.loads(r["output_json"] or "null"),
                "teacher": f"{r['provider']}/{r['model']}",
                "run_id": r["run_id"],
                "created_at": r["created_at"],
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            n += 1
    return n


# ----------------------------------------------------------- DistilledJudge
class DistilledJudge:
    """Confidence-gated local decision model for P_sel, P_suf, and P_nbr."""

    def __init__(
        self,
        heads: dict[str, LogisticHead],
        *,
        embed_model: str = "",
        trained_on_rows: int = 0,
        created_at: str = "",
    ):
        self.heads = heads
        self.embed_model = embed_model
        self.trained_on_rows = trained_on_rows
        self.created_at = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")

    @classmethod
    def train_from_db(
        cls,
        db: Database,
        *,
        embedder=None,
        min_rows: int = 2,
    ) -> "DistilledJudge":
        rows = [
            dict(r)
            for r in db.query_all(
                "SELECT prompt_name, prompt, input_json, output_json, parse_ok "
                "FROM judge_log WHERE parse_ok=1 ORDER BY id"
            )
        ]
        ex = extract_examples_from_rows(rows)
        emb_map: dict[str, np.ndarray] = {}
        emb_model_name = getattr(embedder, "model", "") if embedder is not None else ""
        if embedder is not None:
            texts: set[str] = set()
            for r in ex["P_sel"]:
                texts.add(r["query"])
                texts.add(r["cat_text"])
            for r in ex["P_suf"]:
                texts.add(r["query"])
                texts.update(r["mem_texts"])
            for r in ex["P_nbr"]:
                texts.add(r["query"])
                texts.update(r["mem_texts"])
                texts.add(r["cand_text"])
            ordered = sorted(t for t in texts if t)
            if ordered:
                vecs = embedder.embed(ordered)
                emb_map = dict(zip(ordered, vecs))

        heads: dict[str, LogisticHead] = {}
        if len(ex["P_sel"]) >= min_rows:
            X_sel = np.vstack([
                featurize_sel(
                    r["query"], r["cat_name"], r["cat_desc"],
                    q_vec=emb_map.get(r["query"]), cat_vec=emb_map.get(r["cat_text"]),
                )
                for r in ex["P_sel"]
            ])
            y_sel = np.asarray([r["label"] for r in ex["P_sel"]], dtype=np.float64)
            heads["P_sel"] = fit_head(X_sel, y_sel)

        if len(ex["P_suf"]) >= min_rows:
            X_suf = np.vstack([
                featurize_suf(
                    r["query"], r["mem_texts"],
                    q_vec=emb_map.get(r["query"]),
                    mem_vecs=[emb_map.get(t) for t in r["mem_texts"]],
                )
                for r in ex["P_suf"]
            ])
            y_suf = np.asarray([r["label"] for r in ex["P_suf"]], dtype=np.float64)
            heads["P_suf"] = fit_head(X_suf, y_suf)

        if len(ex["P_nbr"]) >= min_rows:
            X_nbr = np.vstack([
                featurize_nbr(
                    r["query"], r["mem_texts"], r["cand_text"],
                    q_vec=emb_map.get(r["query"]),
                    mem_vecs=[emb_map.get(t) for t in r["mem_texts"]],
                    cand_vec=emb_map.get(r["cand_text"]),
                )
                for r in ex["P_nbr"]
            ])
            y_nbr = np.asarray([r["label"] for r in ex["P_nbr"]], dtype=np.float64)
            heads["P_nbr"] = fit_head(X_nbr, y_nbr)

        if not heads:
            raise ValueError(f"not enough parse_ok=1 judge_log rows to distill (min_rows={min_rows})")

        return cls(heads, embed_model=emb_model_name, trained_on_rows=len(rows))

    # ------------------------------------------------------------ inference
    def _q_vec(self, query: str, q_vec: np.ndarray | None, embedder) -> np.ndarray | None:
        if q_vec is not None:
            return q_vec
        if embedder is not None and (not self.embed_model or getattr(embedder, "model", "") == self.embed_model):
            return embedder.embed([query])[0]
        return None

    def predict_sel(
        self,
        query: str,
        categories: Sequence[Category],
        *,
        embedder=None,
        q_vec: np.ndarray | None = None,
        conf_threshold: float = 0.55,
    ) -> tuple[list[str], float] | None:
        head = self.heads.get("P_sel")
        if head is None or not categories:
            return None
        qv = self._q_vec(query, q_vec, embedder)
        picked: list[str] = []
        min_conf = 1.0
        for c in categories:
            x = featurize_sel(query, c.name, c.description, q_vec=qv, cat_vec=c.embedding)
            p = head.predict_prob(x)
            conf = abs(p - 0.5) * 2.0
            min_conf = min(min_conf, conf)
            if p >= 0.5:
                picked.append(c.name)
        if min_conf < conf_threshold:
            return None
        return picked, min_conf

    def predict_suf(
        self,
        query: str,
        memory: Sequence[Node],
        *,
        embedder=None,
        q_vec: np.ndarray | None = None,
        conf_threshold: float = 0.55,
    ) -> tuple[dict, float] | None:
        head = self.heads.get("P_suf")
        if head is None:
            return None
        qv = self._q_vec(query, q_vec, embedder)
        x = featurize_suf(
            query, [n.text for n in memory], q_vec=qv, mem_vecs=[n.embedding for n in memory],
        )
        p = head.predict_prob(x)
        conf = abs(p - 0.5) * 2.0
        if conf < conf_threshold:
            return None
        verdict = {
            "sufficient": p >= 0.5,
            "missing": "" if p >= 0.5 else f"local_judge_insufficient (p={p:.2f})",
        }
        return verdict, conf

    def predict_nbr(
        self,
        query: str,
        memory: Sequence[Node],
        candidate: Node,
        *,
        embedder=None,
        q_vec: np.ndarray | None = None,
        conf_threshold: float = 0.55,
    ) -> tuple[dict, float] | None:
        head = self.heads.get("P_nbr")
        if head is None:
            return None
        qv = self._q_vec(query, q_vec, embedder)
        x = featurize_nbr(
            query, [n.text for n in memory], candidate.text,
            q_vec=qv, mem_vecs=[n.embedding for n in memory], cand_vec=candidate.embedding,
        )
        p = head.predict_prob(x)
        conf = abs(p - 0.5) * 2.0
        if conf < conf_threshold:
            return None
        verdict = {"add": p >= 0.5, "reason": f"local_judge (p={p:.2f})"}
        return verdict, conf

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "version": 1,
            "embed_model": self.embed_model,
            "trained_on_rows": self.trained_on_rows,
            "created_at": self.created_at,
            "heads": {k: h.to_dict() for k, h in self.heads.items()},
        }

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: Path | str) -> "DistilledJudge":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        heads = {k: LogisticHead.from_dict(v) for k, v in (d.get("heads") or {}).items()}
        return cls(
            heads,
            embed_model=str(d.get("embed_model") or ""),
            trained_on_rows=int(d.get("trained_on_rows") or 0),
            created_at=str(d.get("created_at") or ""),
        )
