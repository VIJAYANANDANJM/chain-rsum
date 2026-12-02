"""Rate limiting and retry for provider HTTP calls.

- `RateLimiter`: sliding-window requests-per-minute limiter, one per provider
  (free tiers: Gemini ~10-15 RPM, Groq ~30 RPM). Shared across threads.
- `request_with_retry`: retries 429 / 5xx / network errors with backoff, honouring
  the server's Retry-After header when present.
"""
from __future__ import annotations

import logging
import random
import threading
import time
from collections import deque
from typing import Callable, Iterator

import httpx

from .base import LLMError

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class RateLimiter:
    """Sliding 60-second window over requests (rpm) and estimated tokens (tpm).

    0 disables a limit. A single request larger than tpm is allowed once the
    window is empty, so it can never block forever.
    """

    def __init__(self, rpm: int, tpm: int = 0, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.rpm = rpm
        self.tpm = tpm
        self._clock = clock
        self._sleep = sleep
        self._stamps: deque[tuple[float, int]] = deque()  # (time, tokens)
        self._lock = threading.Lock()

    def acquire(self, tokens: int = 0) -> float:
        """Block until a request (with ~`tokens` tokens) fits. Returns seconds waited."""
        if self.rpm <= 0 and self.tpm <= 0:
            return 0.0
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._stamps and now - self._stamps[0][0] >= 60.0:
                    self._stamps.popleft()
                used = sum(t for _, t in self._stamps)
                rpm_ok = self.rpm <= 0 or len(self._stamps) < self.rpm
                tpm_ok = self.tpm <= 0 or not self._stamps or used + tokens <= self.tpm
                if rpm_ok and tpm_ok:
                    self._stamps.append((now, tokens))
                    return waited
                wait = 60.0 - (now - self._stamps[0][0]) + 0.05
            self._sleep(wait)
            waited += wait


_limiters: dict[str, RateLimiter] = {}
_limiters_lock = threading.Lock()


def limiter_for(key: str, rpm: int, tpm: int = 0) -> RateLimiter:
    """One shared limiter per key (provider, or provider/model when limits are per model)."""
    with _limiters_lock:
        lim = _limiters.get(key)
        if lim is None or lim.rpm != rpm or lim.tpm != tpm:
            lim = _limiters[key] = RateLimiter(rpm, tpm)
        return lim


def estimate_tokens(messages: list[dict], max_tokens: int | None) -> int:
    """Rough pre-call token estimate (~4 chars/token) used only for TPM pacing."""
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    return chars // 4 + (max_tokens or 600)


def _retry_after_seconds(resp: httpx.Response) -> float | None:
    val = resp.headers.get("retry-after")
    if val:
        try:
            return float(val)
        except ValueError:
            return None
    return None


def request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    limiter: RateLimiter | None,
    max_retries: int = 4,
    tokens: int = 0,
    **kwargs,
) -> httpx.Response:
    """Send a request; retry transient failures. Raises LLMError on final failure.

    Error messages never include request headers or URLs with keys.
    """
    attempt = 0
    quota_waited = 0.0
    while True:
        if limiter:
            limiter.acquire(tokens)
        try:
            resp = client.request(method, url, **kwargs)
        except httpx.HTTPError as e:
            if attempt >= max_retries:
                raise LLMError(f"network error after {attempt + 1} attempts: {type(e).__name__}") from None
            delay = min(2 ** attempt, 30) + random.uniform(0, 0.5)
            log.warning("network error (%s); retrying in %.1fs", type(e).__name__, delay)
            time.sleep(delay)
            attempt += 1
            continue

        if resp.status_code < 400:
            return resp
        if resp.status_code == 429 and is_daily_quota(resp):
            # Daily caps (e.g. Groq 200k tokens/day) refill in a rolling window. Batch runs
            # may wait (set_quota_wait); interactive use fails fast with a clear error.
            delay = (_retry_after_seconds(resp) or 300.0) + random.uniform(0, 1)
            if quota_waited + delay > QUOTA_WAIT["max_s"]:
                raise LLMError(f"daily quota exhausted: {_error_message(resp)}", status=429,
                               daily=True)
            log.warning("daily quota reached (%s); waiting %.0fs for it to refill "
                        "(%.0f min waited so far)", _quota_kind(resp), delay, quota_waited / 60)
            time.sleep(delay)
            quota_waited += delay
            continue
        if resp.status_code in RETRYABLE_STATUS and attempt < max_retries:
            delay = _retry_after_seconds(resp) or min(2 ** (attempt + 1), 60)
            delay += random.uniform(0, 0.5)
            log.warning("HTTP %s; retrying in %.1fs (attempt %d/%d)",
                        resp.status_code, delay, attempt + 1, max_retries)
            time.sleep(delay)
            attempt += 1
            continue
        raise LLMError(f"HTTP {resp.status_code}: {_error_message(resp)}", status=resp.status_code)


def stream_sse(client: httpx.Client, url: str, *, limiter: RateLimiter | None,
               max_retries: int = 4, tokens: int = 0, **kwargs) -> Iterator[str]:
    """POST and yield the `data:` payloads of a Server-Sent-Events response.

    Transient errors are retried only *before* the first payload is yielded, so a
    retry can never duplicate text already shown. Daily quotas raise immediately
    (streaming is only used interactively). "[DONE]" ends the stream.
    """
    attempt = 0
    yielded = False
    while True:
        if limiter:
            limiter.acquire(tokens)
        try:
            with client.stream("POST", url, **kwargs) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    if resp.status_code == 429 and is_daily_quota(resp):
                        raise LLMError(f"daily quota exhausted: {_error_message(resp)}",
                                       status=429, daily=True)
                    if resp.status_code in RETRYABLE_STATUS and attempt < max_retries:
                        delay = (_retry_after_seconds(resp) or min(2 ** (attempt + 1), 60)) \
                            + random.uniform(0, 0.5)
                        log.warning("HTTP %s (stream); retrying in %.1fs", resp.status_code, delay)
                        time.sleep(delay)
                        attempt += 1
                        continue
                    raise LLMError(f"HTTP {resp.status_code}: {_error_message(resp)}",
                                   status=resp.status_code)
                for line in resp.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    if data:
                        yielded = True
                        yield data
                return
        except httpx.HTTPError as e:
            if yielded or attempt >= max_retries:
                raise LLMError(f"stream interrupted: {type(e).__name__}") from None
            time.sleep(min(2 ** attempt, 30) + random.uniform(0, 0.5))
            attempt += 1


# Max total seconds one request may wait for a *daily* quota to refill. 0 = fail fast
# (interactive app). Batch runners raise it with set_quota_wait().
QUOTA_WAIT = {"max_s": 0.0}


def set_quota_wait(seconds: float) -> None:
    QUOTA_WAIT["max_s"] = max(0.0, float(seconds))


_DAILY_MARKERS = ("per day", "(tpd)", "(rpd)", "daily", "perday")


def is_daily_quota(resp: httpx.Response) -> bool:
    msg = _error_message(resp).lower()
    return any(m in msg for m in _DAILY_MARKERS)


def _quota_kind(resp: httpx.Response) -> str:
    msg = _error_message(resp).lower()
    if "tokens per day" in msg or "(tpd)" in msg:
        return "tokens per day"
    if "requests per day" in msg or "(rpd)" in msg:
        return "requests per day"
    return "daily limit"


def _error_message(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("message", err))[:300]
        return str(err)[:300]
    except Exception:
        return resp.text[:300]
