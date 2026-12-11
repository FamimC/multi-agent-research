"""All the knobs in one place."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Technical failures (crash, timeout): how many times to try the same call.
    max_tries: int = 3
    # Wait between tries: 0.5s, then 1s, then 2s... ("exponential backoff").
    backoff_seconds: float = 0.5
    # Give up on a single model call after this many seconds.
    call_timeout_seconds: float = 60.0
    # Quality failures: how many rounds a worker gets to satisfy the judge.
    max_rounds: int = 2
    # The judge's score (1-5) must reach this to pass.
    pass_score: int = 3
    # The planner may split a question into at most this many sub-tasks.
    max_subtasks: int = 4
    # Which Claude model to use for real runs.
    model: str = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
