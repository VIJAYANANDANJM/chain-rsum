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
from typing import Callable

import httpx

from .base import LLMError

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class RateLimiter:
    def __init__(self, rpm: int, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.rpm = rpm
        self._clock = clock
        self._sleep = sleep
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Block until a request slot is free. Returns seconds waited."""
        if self.rpm <= 0:
            return 0.0
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._stamps and now - self._stamps[0] >= 60.0:
                    self._stamps.popleft()
                if len(self._stamps) < self.rpm:
                    self._stamps.append(now)
                    return waited
                wait = 60.0 - (now - self._stamps[0]) + 0.05
            self._sleep(wait)
            waited += wait


_limiters: dict[str, RateLimiter] = {}
_limiters_lock = threading.Lock()


def limiter_for(provider: str, rpm: int) -> RateLimiter:
    with _limiters_lock:
        lim = _limiters.get(provider)
        if lim is None or lim.rpm != rpm:
            lim = _limiters[provider] = RateLimiter(rpm)
        return lim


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
    **kwargs,
) -> httpx.Response:
    """Send a request; retry transient failures. Raises LLMError on final failure.

    Error messages never include request headers or URLs with keys.
    """
    attempt = 0
    while True:
        if limiter:
            limiter.acquire()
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
        if resp.status_code in RETRYABLE_STATUS and attempt < max_retries:
            delay = _retry_after_seconds(resp) or min(2 ** (attempt + 1), 60)
            delay += random.uniform(0, 0.5)
            log.warning("HTTP %s; retrying in %.1fs (attempt %d/%d)",
                        resp.status_code, delay, attempt + 1, max_retries)
            time.sleep(delay)
            attempt += 1
            continue
        raise LLMError(f"HTTP {resp.status_code}: {_error_message(resp)}", status=resp.status_code)


def _error_message(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("message", err))[:300]
        return str(err)[:300]
    except Exception:
        return resp.text[:300]
