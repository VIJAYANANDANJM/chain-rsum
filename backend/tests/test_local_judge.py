"""Tests for Review 3 Distilled Local Judge (judge_log extraction, training, routing, API)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from app.db import Database
from app.dialogue import USER, Turn
from app.engines import ChainRsumEngine, make_engine
from app.llm.base import ChatResult
from app.llm.cache import CachedLLM
from app.memory.models import Category, Node
from app.memory.store import MemoryStore
from app.pipeline.config import ChainRsumConfig, variant
from app.pipeline.judge import neighbour_helps, select_categories
from app.pipeline.local_judge import (
    DistilledJudge,
    export_judge_jsonl,
    extract_examples_from_rows,
    judge_log_counts,
)
from app.pipeline.searcher import search
from app.prompts import render
from app.trace import Trace
from tests.test_api import make_client, send, signup
from tests.test_read_path import QA, QB, QC, JudgeLLM, VecEmbed, make_store


def _populate_teacher_logs(db: Database, embedder=None) -> MemoryStore:
    """Populate realistic P_sel, P_suf, P_nbr teacher decisions in `judge_log`."""
    st = make_store(db)
    llm = CachedLLM(JudgeLLM(), db=None)
    cfg = ChainRsumConfig(anchors_per_chain=1, include_newest=False)

    # Seed balanced positive & negative examples for P_sel, P_suf, P_nbr
    search(QA, st, llm, embedder or VecEmbed(), cfg, Trace(), db=db, run_id="seed")
    search(QB, st, llm, embedder or VecEmbed(), cfg, Trace(), db=db, run_id="seed")
    search(QC, st, llm, embedder or VecEmbed(), cfg, Trace(), db=db, run_id="seed")

    # Add an extra negative P_nbr example + a malformed parse_ok=0 row (must be ignored)
    n_h1 = st.get("Health#1")
    n_h2 = st.get("Health#2")
    neighbour_helps(llm, db, QA, [n_h2], n_h1, run_id="seed", profile=st.profile)
    db.execute(
        "INSERT INTO judge_log(prompt_name, prompt, input_json, provider, model, raw_output, "
        "output_json, parse_ok, attempts) VALUES (?,?,?,?,?,?,?,?,?)",
        ("P_sel", "broken prompt", '{"query":"x","categories":["Health"]}', "fake", "j",
         "bad", '["Health"]', 0, 2),
    )
    return st


def test_extract_export_and_distill_roundtrip(tmp_path):
    db = Database(tmp_path / "j.db")
    st = _populate_teacher_logs(db)

    counts = judge_log_counts(db)
    assert counts["P_sel"] == 3  # malformed parse_ok=0 ignored
    assert counts["P_suf"] >= 3
    assert counts["P_nbr"] >= 2

    rows = [dict(r) for r in db.query_all("SELECT * FROM judge_log")]
    ex = extract_examples_from_rows(rows)
    assert len(ex["P_sel"]) == 6  # 3 queries x 2 categories
    assert any(r["label"] == 1.0 for r in ex["P_sel"]) and any(r["label"] == 0.0 for r in ex["P_sel"])

    jsonl_path = tmp_path / "export.jsonl"
    exported = export_judge_jsonl(db, jsonl_path)
    assert exported == counts["total"]
    assert jsonl_path.exists()

    model = DistilledJudge.train_from_db(db, embedder=VecEmbed(), min_rows=2)
    assert set(model.heads) == {"P_sel", "P_suf", "P_nbr"}
    assert model.heads["P_sel"].metrics["accuracy"] >= 50.0

    artifact = tmp_path / "distilled_judge.json"
    model.save(artifact)
    loaded = DistilledJudge.load(artifact)
    assert loaded.trained_on_rows == counts["total"]
    assert loaded.embed_model == "vec"
    assert loaded.heads["P_suf"].weights == model.heads["P_suf"].weights


def test_pure_local_judge_eliminates_remote_judge_calls(tmp_path):
    db = Database(tmp_path / "local.db")
    st = _populate_teacher_logs(db)
    artifact = tmp_path / "distilled_judge.json"

    # Train without embedder too (pure lexical + structural features) and save
    DistilledJudge.train_from_db(db, embedder=None, min_rows=2).save(artifact)

    # Fresh SpyLLM checks how many remote LLM calls are actually made
    spy = JudgeLLM()
    cfg = ChainRsumConfig(
        anchors_per_chain=1, include_newest=False,
        local_judge=True, local_judge_conf=0.0, local_judge_path=str(artifact),
    )
    eng = ChainRsumEngine(CachedLLM(spy, db=None), embedder=VecEmbed(), store=st, cfg=cfg, log_db=db)
    reply = eng.respond([Turn(USER, QA)])
    # Only P_r (response generation) called the remote LLM! 0 P_sel/P_suf/P_nbr API calls!
    assert spy.kinds == ["P_r"]
    assert reply.usage["total_calls"] == 1
    sel_ev = [e for e in reply.trace if e["type"] == "categories_selected"][0]
    assert sel_ev["judge_source"] == "local"


def test_confidence_gating_escalates_uncertain_decisions_to_llm(tmp_path):
    db = Database(tmp_path / "gate.db")
    st = _populate_teacher_logs(db)
    artifact = tmp_path / "distilled_judge.json"
    DistilledJudge.train_from_db(db, embedder=VecEmbed(), min_rows=2).save(artifact)

    # Unreachably high conf_threshold=0.9999 -> forces safe escalation to remote LLM
    spy = JudgeLLM()
    tr = Trace()
    cfg = ChainRsumConfig(
        anchors_per_chain=1, include_newest=False,
        local_judge=True, local_judge_conf=0.9999, local_judge_path=str(artifact),
    )
    res = search(QB, st, CachedLLM(spy, db=None), VecEmbed(), cfg, tr, db=db)
    assert "P_sel" in spy.kinds and "P_suf" in spy.kinds
    assert [e for e in tr.events if e["type"] == "categories_selected"][0]["judge_source"] == "llm"
    assert res.stop_reason == "sufficient"


def test_missing_local_judge_artifact_falls_back_gracefully(tmp_path):
    db = Database(tmp_path / "miss.db")
    st = make_store(db)
    spy = JudgeLLM()
    tr = Trace()
    cfg = ChainRsumConfig(local_judge=True, local_judge_path=str(tmp_path / "does_not_exist.json"))
    res = search(QA, st, CachedLLM(spy, db=None), VecEmbed(), cfg, tr, db=db)
    assert tr.of_type("local_judge_unavailable")
    assert res.stop_reason == "sufficient" and "P_sel" in spy.kinds
    assert variant("V9-LOCAL").local_judge is True
    assert variant("V9-LOCAL-PURE").local_judge_conf == 0.0


def test_eval_local_judge_api_endpoints(tmp_path):
    c, _, _ = make_client(tmp_path)
    signup(c)

    st0 = c.get("/api/eval/local-judge").json()
    assert st0["trained"] is False and st0["log_counts"]["total"] == 0
    # Insufficient judge_log rows -> 400
    assert c.post("/api/eval/local-judge/distill").status_code == 400

    # Generate teacher calls via Lab chat
    evs = c.post("/api/lab/presets/health_work/load", json={})
    assert evs.status_code == 200
    prof = c.get("/api/lab/profiles").json()[0]
    chat = c.post("/api/chats", json={"mode": "lab", "profile_id": prof["id"]}).json()
    send(c, chat["id"], "What should I cook tonight?", engine="chainrsum")
    send(c, chat["id"], "What was my job before the promotion?", engine="chainrsum")

    st1 = c.get("/api/eval/local-judge").json()
    assert st1["log_counts"]["P_sel"] >= 2 and st1["log_counts"]["P_suf"] >= 2

    dist = c.post("/api/eval/local-judge/distill").json()
    assert dist["trained"] is True and "P_sel" in dist["heads"]

