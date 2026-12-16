"""Robust JSON handling for decision prompts (spec §8.4).

Policy: ask in JSON mode -> parse (fence/think-tag tolerant) -> validate ->
if invalid, retry ONCE with the schema restated -> if still invalid, return the
caller's safe fallback (e.g. "no new facts", "not sufficient", "don't add").
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from .base import LLMError, Message

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def parse_json(text: str) -> Any:
    """Extract the first JSON value from model output.

    Handles ```json fences, <think>...</think> reasoning blocks and leading/trailing
    prose. Raises ValueError if nothing parses.
    """
    if text is None:
        raise ValueError("empty output")
    s = _THINK_RE.sub("", text).strip()
    fence = _FENCE_RE.search(s)
    if fence:
        s = fence.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch in "[{":
            try:
                value, _ = dec.raw_decode(s[i:])
                return value
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON found in output: {s[:120]!r}")


@dataclass
class JsonResult:
    value: Any            # validated value, or the fallback
    ok: bool              # False -> fallback was used
    attempts: int         # 1 or 2 model calls
    raw: str              # raw text of the last attempt ("" if the call errored)
    error: str = ""


def chat_json(
    llm,
    messages: list[Message],
    *,
    validate: Callable[[Any], Any] = lambda x: x,
    fallback: Any,
    schema_hint: str,
    purpose: str = "",
    temperature: float = 0.0,
    max_tokens: int | None = None,
    json_mode: bool = True,
) -> JsonResult:
    """Call `llm` in JSON mode with retry-once-then-fallback.

    `validate(parsed)` must return the cleaned value or raise (ValueError, KeyError,
    TypeError) if the shape is wrong.

    `json_mode=False` for prompts whose answer is a JSON *array* (P_sel, P_cat):
    OpenAI-style JSON mode (Groq) only accepts objects and rejects arrays with HTTP 400.
    """
    convo = list(messages)
    raw, last_err = "", ""
    for attempt in (1, 2):
        try:
            r = llm.chat(convo, temperature=temperature, json_mode=json_mode,
                         max_tokens=max_tokens, purpose=purpose)
            raw = r.text
            return JsonResult(validate(parse_json(raw)), True, attempt, raw)
        except LLMError as e:
            last_err = f"LLMError: {e}"
            # Provider error: retry once with the same messages, then fall back.
            continue
        except (ValueError, KeyError, TypeError) as e:
            last_err = f"{type(e).__name__}: {e}"
            convo = [
                *messages,
                {"role": "assistant", "content": raw or ""},
                {"role": "user", "content": (
                    "Your previous reply was not valid JSON in the required format. "
                    f"Reply again with ONLY valid JSON matching: {schema_hint}"
                )},
            ]
    return JsonResult(fallback, False, 2, raw, last_err)
