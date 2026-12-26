"""Read-path LLM decisions: P_sel (R3), P_suf (R7), P_nbr (R5).

All three go through `judge_json`, so every call is logged to `judge_log`
(future local-judge distillation). Fallbacks (spec §8.4):
  P_sel malformed -> ALL categories (fail open: better extra memory than none;
                     a real [] from the model still means "no memory needed")
  P_suf malformed -> not sufficient
  P_nbr malformed -> don't add
"""
from __future__ import annotations

from pathlib import Path

from ..config import get_settings
from ..llm.json_utils import JsonResult
from ..llm.judge_log import judge_json
from ..memory.models import Category, Node
from ..prompts import render
from .config import ChainRsumConfig
from .local_judge import DistilledJudge


def resolve_local_judge(cfg: ChainRsumConfig) -> DistilledJudge | None:
    """Load the distilled local judge if `cfg.local_judge` is enabled and file exists."""
    if not cfg.local_judge:
        return None
    p = Path(cfg.local_judge_path) if cfg.local_judge_path else get_settings().distilled_judge_path
    if not p.exists():
        return None
    try:
        return DistilledJudge.load(p)
    except Exception:  # noqa: BLE001 - safely fall back to remote LLM if file is corrupt
        return None


def _bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "yes"):
        return True
    if isinstance(v, str) and v.strip().lower() in ("false", "no"):
        return False
    raise ValueError(f"expected boolean, got {v!r}")


def render_categories(categories: list[Category]) -> str:
    return "\n" + "\n".join(f"- {c.name}: {c.description}" for c in categories)


def node_label(n: Node) -> str:
    return f"[{n.category} v{n.version}]"


def render_nodes(nodes: list[Node]) -> str:
    if not nodes:
        return "(empty)"
    return "\n".join(f"{node_label(n)} {n.text}" for n in nodes)


def select_categories(llm, db, query: str, categories: list[Category], run_id=None, profile=None,
                      recent_dialogue: str = "",
                      *, local_judge: DistilledJudge | None = None, embedder=None,
                      q_vec=None, conf_threshold: float = 0.55):
    """Returns (selected names in the store's spelling, JsonResult)."""
    if local_judge is not None:
        pred = local_judge.predict_sel(
            query, categories, embedder=embedder, q_vec=q_vec, conf_threshold=conf_threshold,
        )
        if pred is not None:
            picked, conf = pred
            return picked, JsonResult(picked, ok=True, raw=f"local_judge:{conf:.3f}", attempts=0)

    names = {c.name.lower(): c.name for c in categories}
    leaf_counts: dict[str, list[str]] = {}
    for c in categories:  # "Sleep" also selects "Health › Sleep" when unambiguous
        leaf_counts.setdefault(c.name.split(" › ")[-1].lower(), []).append(c.name)
    for leaf, full in leaf_counts.items():
        if len(full) == 1:
            names.setdefault(leaf, full[0])

    def validate(x):
        if isinstance(x, dict):
            lists = [v for v in x.values() if isinstance(v, list)]
            if len(lists) != 1:
                raise ValueError("expected a JSON list of category names")
            x = lists[0]
        if not isinstance(x, list) or not all(isinstance(i, str) for i in x):
            raise ValueError("expected a JSON list of category names")
        out = []
        for i in x:
            n = names.get(i.strip().lower())
            if n and n not in out:
                out.append(n)
        return out

    dialogue_text = recent_dialogue.strip() if recent_dialogue else "(none)"
    msgs = [{"role": "user", "content": render("P_sel", categories=render_categories(categories),
                                                dialogue=dialogue_text, query=query)}]
    res = judge_json(llm, db, prompt_name="P_sel", messages=msgs,
                     inputs={"query": query, "recent_dialogue": recent_dialogue.strip(),
                             "categories": [c.name for c in categories]},
                     validate=validate, fallback=[c.name for c in categories],
                     schema_hint='["Category", ...] or []', run_id=run_id, profile=profile,
                     json_mode=False)  # answer is an array; JSON mode rejects arrays
    return res.value, res


def is_sufficient(llm, db, query: str, memory: list[Node], run_id=None, profile=None,
                  *, local_judge: DistilledJudge | None = None, embedder=None,
                  q_vec=None, conf_threshold: float = 0.55):
    if local_judge is not None:
        pred = local_judge.predict_suf(
            query, memory, embedder=embedder, q_vec=q_vec, conf_threshold=conf_threshold,
        )
        if pred is not None:
            verdict, conf = pred
            return verdict, JsonResult(verdict, ok=True, raw=f"local_judge:{conf:.3f}", attempts=0)

    def validate(x):
        return {"sufficient": _bool(x["sufficient"]), "missing": str(x.get("missing") or "")}

    msgs = [{"role": "user", "content": render("P_suf", memory=render_nodes(memory), query=query)}]
    res = judge_json(llm, db, prompt_name="P_suf", messages=msgs,
                     inputs={"query": query, "memory": [n.node_id for n in memory]},
                     validate=validate, fallback={"sufficient": False, "missing": ""},
                     schema_hint='{"sufficient": true|false, "missing": "..."}', run_id=run_id, profile=profile)
    return res.value, res


def neighbour_helps(llm, db, query: str, memory: list[Node], candidate: Node, run_id=None,
                    profile=None, *, local_judge: DistilledJudge | None = None, embedder=None,
                    q_vec=None, conf_threshold: float = 0.55):
    if local_judge is not None:
        pred = local_judge.predict_nbr(
            query, memory, candidate, embedder=embedder, q_vec=q_vec, conf_threshold=conf_threshold,
        )
        if pred is not None:
            verdict, conf = pred
            return verdict, JsonResult(verdict, ok=True, raw=f"local_judge:{conf:.3f}", attempts=0)

    def validate(x):
        return {"add": _bool(x["add"]), "reason": str(x.get("reason") or "")}

    msgs = [{"role": "user", "content": render("P_nbr", memory=render_nodes(memory),
                                                node=f"{node_label(candidate)} {candidate.text}",
                                                query=query)}]
    res = judge_json(llm, db, prompt_name="P_nbr", messages=msgs,
                     inputs={"query": query, "memory": [n.node_id for n in memory],
                             "candidate": candidate.node_id},
                     validate=validate, fallback={"add": False, "reason": "fallback"},
                     schema_hint='{"add": true|false, "reason": "..."}', run_id=run_id, profile=profile)
    return res.value, res
