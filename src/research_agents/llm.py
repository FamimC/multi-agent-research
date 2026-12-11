"""The language model behind the agents: Claude for real runs, a fake for demos and tests.

Every agent talks to the model through one tiny interface:

    llm.complete(system, prompt, meta) -> str

`meta` says who is calling (planner, worker, judge, synthesizer) and for which
sub-task. Claude ignores it; the fake model uses it to decide how to behave.

The FakeLLM can be told to misbehave on purpose, which is how the demo shows
what the pipeline does when an agent fails:

    crash_once      the first call raises an error, later calls work
    crash_always    every call raises an error
    timeout_once    the first call hangs past the timeout, later calls work
    timeout_always  every call hangs
    bad_once        the first answer is poor quality, the retry is good
    bad_always      every answer is poor quality
    broken          (planner or judge only) returns text that is not valid JSON
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

WORKER_FAULTS = {"crash_once", "crash_always", "timeout_once", "timeout_always", "bad_once", "bad_always"}
LOW_QUALITY_MARKER = "Not sure, it depends."


@dataclass(frozen=True)
class CallMeta:
    role: str                 # "planner", "worker", "judge" or "synthesizer"
    task_id: int | None = None
    round: int | None = None


class LLM(Protocol):
    def complete(self, system: str, prompt: str, meta: CallMeta) -> str: ...


class AnthropicLLM:
    """Claude through the Anthropic API."""

    def __init__(self, model: str, timeout_seconds: float = 60.0):
        import anthropic

        # max_retries=0 because this project does its own retries (reliability.py),
        # so every retry is visible in the run's timeline.
        self._client = anthropic.Anthropic(timeout=timeout_seconds, max_retries=0)
        self.model = model

    def complete(self, system: str, prompt: str, meta: CallMeta) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=900,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in response.content if getattr(b, "type", "text") == "text").strip()


@dataclass
class FakeLLM:
    """A predictable stand-in model with optional, deliberate failures.

    faults: {task_id or "planner"/"judge": fault name}, e.g. {2: "crash_once"}
    work_seconds: pretend each worker call takes this long (to show parallelism)
    hang_seconds: how long a "timeout" fault hangs for
    """

    faults: dict = field(default_factory=dict)
    work_seconds: float = 0.0
    hang_seconds: float = 2.0
    calls: list[tuple[CallMeta, str]] = field(default_factory=list)  # every prompt, for tests

    def __post_init__(self):
        self._lock = threading.Lock()
        self._counts: dict[tuple, int] = {}

    def _count(self, meta: CallMeta) -> int:
        with self._lock:
            key = (meta.role, meta.task_id)
            self._counts[key] = self._counts.get(key, 0) + 1
            return self._counts[key]

    def complete(self, system: str, prompt: str, meta: CallMeta) -> str:
        with self._lock:
            self.calls.append((meta, prompt))
        n = self._count(meta)
        return getattr(self, f"_{meta.role}")(prompt, meta, n)

    # --- one method per role -------------------------------------------------

    def _planner(self, prompt: str, meta: CallMeta, n: int) -> str:
        if self.faults.get("planner") == "broken":
            return "Good question! I'd look at the background, the facts and the risks."
        topic = prompt.split("QUESTION:", 1)[-1].strip()
        return json.dumps(
            {
                "subtasks": [
                    {"id": 1, "question": f"What is the background to: {topic}"},
                    {"id": 2, "question": f"What are the key facts and current state of: {topic}"},
                    {"id": 3, "question": f"What are the main risks and open questions for: {topic}"},
                ]
            }
        )

    def _worker(self, prompt: str, meta: CallMeta, n: int) -> str:
        fault = self.faults.get(meta.task_id)
        if fault == "crash_always" or (fault == "crash_once" and n == 1):
            raise RuntimeError("simulated crash: the worker's API call failed")
        if fault == "timeout_always" or (fault == "timeout_once" and n == 1):
            time.sleep(self.hang_seconds)
        if fault == "bad_always" or (fault == "bad_once" and meta.round == 1):
            return LOW_QUALITY_MARKER
        if self.work_seconds:
            time.sleep(self.work_seconds)
        sub = prompt.split("SUB-QUESTION:", 1)[-1].split("\n", 1)[0].strip()
        return (
            f"(Simulated research for: {sub}) Finding 1: a specific, relevant fact. "
            "Finding 2: a second concrete point with an example. "
            "Finding 3: a caveat about what is uncertain and why."
        )

    def _judge(self, prompt: str, meta: CallMeta, n: int) -> str:
        if self.faults.get("judge") == "broken":
            return "Looks great to me, well done!"
        if LOW_QUALITY_MARKER in prompt.split("ANSWER:", 1)[-1]:
            return json.dumps(
                {"score": 1, "feedback": "Too vague. Give three concrete findings and note any uncertainty."}
            )
        return json.dumps({"score": 4, "feedback": "Specific and relevant."})

    def _synthesizer(self, prompt: str, meta: CallMeta, n: int) -> str:
        return "(Simulated summary) The completed sections are combined below."
