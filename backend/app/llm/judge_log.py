"""Judge-call logging (P_sel, P_suf, P_nbr) for future local-judge distillation.

Every read-path decision must go through `judge_json()` so that the prompt, the
structured input, the model id and the decision are written to `judge_log`.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from ..db import Database
from .base import Message
from .json_utils import JsonResult, chat_json

JUDGE_PROMPTS = {"P_sel", "P_suf", "P_nbr"}


def log_judge_call(db: Database, *, prompt_name: str, messages: list[Message],
                   inputs: dict, provider: str, model: str, result: JsonResult,
                   run_id: str | None = None, profile: str | None = None) -> None:
    prompt_text = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages)
    db.execute(
        "INSERT INTO judge_log(prompt_name, prompt, input_json, provider, model, raw_output, "
        "output_json, parse_ok, attempts, run_id, profile) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (prompt_name, prompt_text, json.dumps(inputs, ensure_ascii=False), provider, model,
         result.raw, json.dumps(result.value, ensure_ascii=False), int(result.ok),
         result.attempts, run_id, profile),
    )


def judge_json(llm, db: Database | None, *, prompt_name: str, messages: list[Message],
               inputs: dict, validate: Callable[[Any], Any], fallback: Any,
               schema_hint: str, run_id: str | None = None,
               profile: str | None = None, json_mode: bool = True) -> JsonResult:
    if prompt_name not in JUDGE_PROMPTS:
        raise ValueError(f"unknown judge prompt {prompt_name!r}")
    res = chat_json(llm, messages, validate=validate, fallback=fallback,
                    schema_hint=schema_hint, purpose=prompt_name, json_mode=json_mode)
    if db is not None:
        log_judge_call(db, prompt_name=prompt_name, messages=messages, inputs=inputs,
                       provider=llm.provider, model=llm.model, result=res, run_id=run_id,
                       profile=profile)
    return res
