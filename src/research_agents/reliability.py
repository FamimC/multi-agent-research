"""Retries, backoff and timeouts for model calls.

Model APIs fail in two ways that a retry often fixes:
  * errors: a network blip, rate limit or server error;
  * hangs: the call takes far too long.

`call_with_retries` tries a call up to `max_tries` times, waiting a bit longer
each time (exponential backoff, so a struggling service gets breathing room),
and abandons any single try that runs past the timeout.

Note on timeouts: Python cannot forcibly stop a running thread. A timed-out
call keeps running in the background and its result is ignored. For HTTP calls
you would also set the client's own timeout so the request itself is dropped.
"""

from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass, field
from typing import Callable, TypeVar

T = TypeVar("T")


class CallTimedOut(Exception):
    pass


@dataclass
class Attempt:
    number: int
    ok: bool
    error: str | None
    seconds: float
    finished_at: float  # time.perf_counter() when this try ended


@dataclass
class RetryOutcome:
    value: object | None
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.attempts) and self.attempts[-1].ok


def run_with_timeout(fn: Callable[[], T], timeout: float) -> T:
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError as exc:
        raise CallTimedOut(f"no response after {timeout:g}s") from exc
    finally:
        pool.shutdown(wait=False)  # don't block on a hung call


def call_with_retries(
    fn: Callable[[], T],
    max_tries: int,
    backoff_seconds: float,
    timeout: float,
    sleep: Callable[[float], None] = time.sleep,
) -> RetryOutcome:
    """Call `fn` until it succeeds or `max_tries` is used up. Never raises."""
    outcome = RetryOutcome(value=None)
    for number in range(1, max_tries + 1):
        start = time.perf_counter()
        try:
            outcome.value = run_with_timeout(fn, timeout)
            end = time.perf_counter()
            outcome.attempts.append(Attempt(number, True, None, end - start, end))
            return outcome
        except Exception as exc:  # any failure counts as one used try
            end = time.perf_counter()
            outcome.attempts.append(Attempt(number, False, f"{type(exc).__name__}: {exc}", end - start, end))
            if number < max_tries:
                sleep(backoff_seconds * (2 ** (number - 1)))
    return outcome
