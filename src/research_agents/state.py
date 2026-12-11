"""The shared state that flows through the graph.

Think of it as the notepad passed from desk to desk. Each node reads what it
needs and returns only the fields it wants to change.

Two fields are lists marked with `operator.add`. That is a "reducer": when
several workers finish at the same time, LangGraph *adds* their entries
together instead of letting one overwrite another. Without it, parallel
workers would erase each other's results.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class SubTask(TypedDict):
    id: int
    question: str


class WorkerResult(TypedDict):
    task_id: int
    round: int          # 1 = first attempt, 2 = retry after judge feedback
    status: str         # "ok" or "failed"
    answer: str | None
    error: str | None
    tries: int          # technical tries used (crash/timeout retries)


class Verdict(TypedDict):
    round: int
    passed: bool
    score: int
    feedback: str
    judged_by: str      # "llm", "fallback" (judge itself failed) or "skipped"


class Event(TypedDict):
    t: float            # seconds since the run started
    node: str
    task_id: int | None
    status: str
    detail: str


class ResearchState(TypedDict, total=False):
    question: str
    started: float
    plan: list[SubTask]
    results: Annotated[list[WorkerResult], operator.add]
    verdicts: dict[int, Verdict]
    events: Annotated[list[Event], operator.add]
    report: str


class WorkerInput(TypedDict):
    """What the planner or judge sends to one worker (via LangGraph's Send)."""

    question: str
    started: float
    task: SubTask
    round: int
    feedback: str | None
