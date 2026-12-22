"""Eval page service: list runs, estimate cost, start/stop a background run, read results.

Runs live in data/runs/<run_id>/ (same files as CLI `eval/runner.py`), using the
unified `execute_run()` pipeline and `evaluate_run()` / `render_markdown_report()`.
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

from ..config import Settings
from ..engines import parse_engine_name
from ..llm.retry import set_quota_wait

RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
ENGINE_CHOICES = [
    ("rsum", "Rsum (paper baseline)"),
    ("chainrsum", "ChainRsum (full)"),
    ("chainrsum:V9-LOCAL", "ChainRsum · local judge (hybrid)"),
    ("chainrsum:V9-LOCAL-PURE", "ChainRsum · local judge (100% local)"),
    ("chainrsum:V9-SPEC", "ChainRsum · spec original start (top-1)"),
    ("chainrsum:V9-FLAT", "ChainRsum · flat categories"),
    ("chainrsum:V11", "ChainRsum · no sufficiency check"),
    ("chainrsum:V6", "ChainRsum · start context only"),
    ("chainrsum:V8", "ChainRsum · no shared-node jump"),
    ("chainrsum:V4", "ChainRsum · newest of selected"),
    ("chainrsum:V2", "ChainRsum · all versions injected"),
    ("chainrsum:V1", "ChainRsum · newest of all"),
    ("chainrsum:V10-EXACT", "ChainRsum · exact dedupe only"),
    ("bm25", "BM25 retrieval (k=3)"),
    ("bm25:5", "BM25 retrieval (k=5)"),
    ("flat_rag", "Flat-RAG dense retrieval (k=5)"),
    ("flat_rag:3", "Flat-RAG dense retrieval (k=3)"),
    ("context_only", "Context only"),
]


class EvalError(ValueError):
    pass


class EvalService:
    def __init__(self, settings: Settings, registry, embedder_factory):
        self.s = settings
        self.registry = registry
        self._embedder_factory = embedder_factory
        self._lock = threading.Lock()
        self._active: dict | None = None  # {"run_id", "thread", "stop"}

    @property
    def runs_dir(self) -> Path:
        return self.s.data_dir / "runs"

    def _dir(self, run_id: str) -> Path:
        if not RUN_ID_RE.match(run_id or ""):
            raise EvalError("invalid run id")
        d = self.runs_dir / run_id
        if not (d / "config.json").exists() and not self._is_active(run_id):
            raise LookupError("run not found")
        return d

    def _is_active(self, run_id: str) -> bool:
        return bool(self._active and self._active["run_id"] == run_id and self._active["thread"].is_alive())

    # -------------------------------------------------------------- options
    def options(self) -> dict:
        raw = self.s.data_dir / "raw"
        from eval.datasets.probes import FILE as PROBES

        avail = {
            "msc": (raw / "msc" / "msc" / "msc_dialogue" / "session_5" / "test.txt").exists(),
            "carecall": (raw / "carecall" / "carecall-memory_en_auto_translated.json").exists(),
            "locomo": (raw / "locomo" / "locomo10.json").exists(),
            "probes": PROBES.exists(),
        }
        return {
            "datasets": [
                {"id": "probes", "label": "Changing-facts probes (ours)", "task": "qa", "available": avail["probes"]},
                {"id": "locomo", "label": "LoCoMo (long conversations)", "task": "qa", "available": avail["locomo"]},
                {"id": "msc", "label": "MSC session 5 (paper)", "task": "response", "available": avail["msc"]},
                {"id": "carecall", "label": "CareCall session 5 (paper)", "task": "response", "available": avail["carecall"]},
            ],
            "engines": [{"id": e, "label": l} for e, l in ENGINE_CHOICES],
            "active": self._active["run_id"] if self._active and self._active["thread"].is_alive() else None,
        }

    # ------------------------------------------------------------- config
    def _parse(self, p: dict) -> dict:
        from eval.runner import TASKS

        dataset = p.get("dataset")
        if dataset not in TASKS:
            raise EvalError("unknown dataset")
        engines = [e for e in (p.get("engines") or []) if e]
        if not engines:
            raise EvalError("choose at least one engine")
        for e in engines:
            try:
                parse_engine_name(e)
            except ValueError as err:
                raise EvalError(str(err)) from None
        n = int(p.get("n") or 5)
        if not 1 <= n <= 1000:
            raise EvalError("n must be between 1 and 1000")
        return {
            "dataset": dataset,
            "session": 0 if TASKS[dataset] == "qa" else 5,
            "engines": engines,
            "n": n,
            "max_targets": int(p.get("max_items") or 0),
            "categories": list(p.get("categories") or []) or None,
            "style": p.get("style") or "paper",
            "reviewed_only": bool(p.get("reviewed_only")),
            "provider": p.get("provider"),
            "model": p.get("model"),
        }

    def estimate(self, params: dict) -> dict:
        from eval.cost import estimate
        from eval.datasets import load_dataset

        cfg = self._parse(params)
        try:
            samples = load_dataset(
                cfg["dataset"],
                session=cfg["session"],
                n=cfg["n"],
                reviewed_only=cfg["reviewed_only"],
                categories=cfg["categories"],
            )
        except FileNotFoundError as e:
            raise EvalError(str(e)) from None
        return estimate(samples, cfg["engines"], max_targets=cfg["max_targets"])

    # ---------------------------------------------------------------- runs
    def start(self, params: dict) -> dict:
        from eval.runner import default_run_id, execute_run

        cfg = self._parse(params)
        with self._lock:
            if self._active and self._active["thread"].is_alive():
                raise EvalError(f"run {self._active['run_id']} is still running; stop it first")
            llm = self.registry.get(cfg["provider"], cfg["model"])
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            run_id = params.get("run_id") or f"{default_run_id(cfg['dataset'], llm.model, session=cfg['session'], n=cfg['n'], style=cfg['style'])}-{stamp}"
            if not RUN_ID_RE.match(run_id):
                raise EvalError("invalid run id")
            out = self.runs_dir / run_id
            stop = threading.Event()
            log_path = out / "run.log"

            def target():
                out.mkdir(parents=True, exist_ok=True)

                def log(msg: str):
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(msg + "\n")

                try:
                    set_quota_wait(float(params.get("quota_wait_hours", 1)) * 3600)
                    emb = (
                        self._embedder_factory()
                        if any(parse_engine_name(e)[0] in ("chainrsum", "flat_rag") for e in cfg["engines"])
                        else None
                    )
                    execute_run(
                        dataset=cfg["dataset"],
                        engines=cfg["engines"],
                        out=out,
                        llm=llm,
                        embedder=emb,
                        session=cfg["session"],
                        n=cfg["n"],
                        max_targets=cfg["max_targets"],
                        style=cfg["style"],
                        reviewed_only=cfg["reviewed_only"],
                        categories=cfg["categories"],
                        should_stop=stop.is_set,
                        log=log,
                        quiet_summary=True,
                    )
                except Exception as e:  # noqa: BLE001 - surfaced via progress.json / run.log
                    log(f"ERROR: {type(e).__name__}: {e}")

            th = threading.Thread(target=target, name=f"eval-{run_id}", daemon=True)
            self._active = {"run_id": run_id, "thread": th, "stop": stop}
            th.start()
        return {"run_id": run_id}

    def stop(self, run_id: str) -> None:
        self._dir(run_id)
        if self._active and self._active["run_id"] == run_id:
            self._active["stop"].set()

    def list(self) -> list[dict]:
        out = []
        if not self.runs_dir.exists():
            return out
        for d in self.runs_dir.iterdir():
            cfg_p = d / "config.json"
            if not cfg_p.exists():
                continue
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            prog = (
                json.loads((d / "progress.json").read_text(encoding="utf-8"))
                if (d / "progress.json").exists()
                else {}
            )
            alive = self._is_active(d.name)
            out.append({
                "run_id": d.name,
                "dataset": cfg.get("dataset"),
                "engines": cfg.get("engines", []),
                "model": cfg.get("model"),
                "started_at": cfg.get("started_at"),
                "status": "running" if alive else prog.get("status", "done" if (d / "summary.json").exists() else "unknown"),
                "done": prog.get("done"),
                "total": prog.get("total"),
            })
        return sorted(out, key=lambda r: r.get("started_at") or "", reverse=True)

    def get(self, run_id: str) -> dict:
        d = self._dir(run_id)
        read = lambda name: json.loads((d / name).read_text(encoding="utf-8")) if (d / name).exists() else None  # noqa: E731
        item = next((r for r in self.list() if r["run_id"] == run_id), None) or {
            "run_id": run_id,
            "status": "running" if self._is_active(run_id) else "unknown",
        }
        log = (d / "run.log").read_text(encoding="utf-8").splitlines()[-30:] if (d / "run.log").exists() else []
        return {
            **item,
            "config": read("config.json"),
            "progress": read("progress.json"),
            "summary": read("summary.json"),
            "log": log,
        }

    def csv(self, run_id: str) -> str:
        d = self._dir(run_id)
        p = d / "predictions.csv"
        if not p.exists():
            from eval.runner import rescore_run_dir

            rescore_run_dir(d, quiet=True)
        return p.read_text(encoding="utf-8")

    # ------------------------------------------------- distilled local judge
    def local_judge_status(self) -> dict:
        from ..pipeline.local_judge import DistilledJudge, judge_log_counts

        counts = judge_log_counts(self.registry.db)
        p = self.s.distilled_judge_path
        out: dict = {"path": str(p), "trained": False, "log_counts": counts}
        if p.exists():
            try:
                m = DistilledJudge.load(p)
                out.update({
                    "trained": True,
                    "embed_model": m.embed_model,
                    "trained_on_rows": m.trained_on_rows,
                    "created_at": m.created_at,
                    "heads": {k: h.metrics for k, h in m.heads.items()},
                })
            except Exception as exc:  # noqa: BLE001
                out["error"] = str(exc)
        return out

    def distill_local_judge(self, use_embed: bool = False, min_rows: int = 2) -> dict:
        from ..pipeline.local_judge import DistilledJudge

        emb = self._embedder_factory() if use_embed else None
        try:
            model = DistilledJudge.train_from_db(self.registry.db, embedder=emb, min_rows=min_rows)
        except ValueError as exc:
            raise EvalError(str(exc)) from None
        model.save(self.s.distilled_judge_path)
        return self.local_judge_status()
