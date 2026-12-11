"""The four agents: planner, worker, judge and synthesizer.

Each agent is a plain Python function that LangGraph calls as a node. They are
created by `make_agents(llm, settings)` so they can share the model and the
settings without global variables.

Failure handling, from small to large:
  1. A model call errors or hangs        -> retry with backoff (reliability.py)
  2. A worker still fails after retries  -> recorded as "failed"; the run continues
  3. A worker's answer is poor           -> the judge rejects it with feedback and
                                            the worker gets another round
  4. The planner or judge returns junk   -> a simple rule-based fallback takes over
  5. Some sections never succeed         -> the report says so, instead of hiding it
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from langgraph.types import Send

from .llm import LLM, CallMeta
from .reliability import call_with_retries
from .settings import Settings
from .state import Event, ResearchState, SubTask, Verdict, WorkerInput, WorkerResult

PLANNER_SYSTEM = """You are the planner in a small research team.
Split the user's question into 2 to {max_subtasks} focused sub-questions that together
answer it and can be researched independently.
Reply with JSON only, in this exact shape:
{{"subtasks": [{{"id": 1, "question": "..."}}, {{"id": 2, "question": "..."}}]}}"""

WORKER_SYSTEM = """You are a research worker answering one sub-question for a larger report.
Write 120-200 words containing three concrete findings.
Be factual and say clearly when something is uncertain or may be out of date.
You have no web access, so never invent statistics, quotes or sources.
If reviewer feedback is included, fix every point it raises."""

JUDGE_SYSTEM = """You are a strict reviewer checking one answer in a research report.
Score it from 1 to 5:
5 = specific, relevant, accurate as far as you can tell, honest about uncertainty
3 = acceptable but could be sharper
1 = vague, off-topic or likely wrong
Reply with JSON only: {"score": <1-5>, "feedback": "<one or two sentences on what to fix>"}"""

SYNTH_SYSTEM = """You write the executive summary of a research report.
Using ONLY the sections provided, write a summary of 100-150 words.
Do not add facts that are not in the sections."""


def parse_json_object(text: str) -> dict:
    """Pull the first {...} object out of a model reply (models sometimes add chatter)."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    return json.loads(text[start : end + 1])


def event(started: float, node: str, status: str, detail: str, task_id: int | None = None, at: float | None = None) -> Event:
    """Create a timeline entry. `at` is a time.perf_counter() value; defaults to now."""
    moment = time.perf_counter() if at is None else at
    return Event(t=round(moment - started, 2), node=node, task_id=task_id, status=status, detail=detail)


def latest_results(state: ResearchState) -> dict[int, WorkerResult]:
    """The most recent result for each sub-task (results keep every round)."""
    latest: dict[int, WorkerResult] = {}
    for r in state.get("results", []):
        if r["task_id"] not in latest or r["round"] >= latest[r["task_id"]]["round"]:
            latest[r["task_id"]] = r
    return latest


def heuristic_verdict(answer: str, round_: int) -> Verdict:
    """Backup judge used only if the real judge fails: a simple length check."""
    ok = len(answer.strip()) >= 120
    return Verdict(
        round=round_,
        passed=ok,
        score=3 if ok else 1,
        feedback="Passed basic checks." if ok else "Too short to be useful. Give concrete findings.",
        judged_by="fallback",
    )


@dataclass
class Agents:
    llm: LLM
    settings: Settings

    def _call(self, system: str, prompt: str, meta: CallMeta):
        s = self.settings
        return call_with_retries(
            lambda: self.llm.complete(system, prompt, meta),
            max_tries=s.max_tries,
            backoff_seconds=s.backoff_seconds,
            timeout=s.call_timeout_seconds,
        )

    # --- planner -----------------------------------------------------------

    def planner(self, state: ResearchState) -> dict:
        q, started = state["question"], state["started"]
        system = PLANNER_SYSTEM.format(max_subtasks=self.settings.max_subtasks)
        outcome = self._call(system, f"QUESTION: {q}", CallMeta("planner"))
        try:
            if not outcome.ok:
                raise ValueError(outcome.attempts[-1].error)
            raw = parse_json_object(str(outcome.value))["subtasks"]
            questions = [str(t["question"]).strip() for t in raw if str(t.get("question", "")).strip()]
            if not questions:
                raise ValueError("empty plan")
            plan = [SubTask(id=i, question=text) for i, text in enumerate(questions[: self.settings.max_subtasks], 1)]
            ev = event(started, "planner", "ok", f"split into {len(plan)} sub-tasks")
        except (ValueError, KeyError, TypeError) as exc:
            # Fallback: research the whole question as a single task.
            plan = [SubTask(id=1, question=q)]
            ev = event(started, "planner", "fallback", f"plan unusable ({exc}); using one task")
        return {"plan": plan, "events": [ev]}

    def dispatch(self, state: ResearchState) -> list[Send]:
        """Fan out: one Send per sub-task. LangGraph runs these workers in parallel."""
        return [
            Send("worker", WorkerInput(question=state["question"], started=state["started"], task=t, round=1, feedback=None))
            for t in state["plan"]
        ]

    # --- worker ------------------------------------------------------------

    def worker(self, inp: WorkerInput) -> dict:
        task, round_, started = inp["task"], inp["round"], inp["started"]
        prompt = f"OVERALL QUESTION: {inp['question']}\nSUB-QUESTION: {task['question']}\nROUND: {round_}\n"
        if inp["feedback"]:
            prompt += f"\nREVIEWER FEEDBACK ON YOUR LAST ANSWER: {inp['feedback']}\n"

        outcome = self._call(WORKER_SYSTEM, prompt, CallMeta("worker", task["id"], round_))

        events = [
            event(started, "worker", "retry", f"try {a.number} failed: {a.error}", task["id"], at=a.finished_at)
            for a in outcome.attempts
            if not a.ok
        ]
        tries = len(outcome.attempts)
        if outcome.ok:
            result = WorkerResult(task_id=task["id"], round=round_, status="ok", answer=str(outcome.value), error=None, tries=tries)
            events.append(event(started, "worker", "ok", f"round {round_} answered after {tries} try(s)", task["id"]))
        else:
            error = outcome.attempts[-1].error
            result = WorkerResult(task_id=task["id"], round=round_, status="failed", answer=None, error=error, tries=tries)
            events.append(event(started, "worker", "failed", f"gave up after {tries} tries", task["id"]))
        return {"results": [result], "events": events}

    # --- judge -------------------------------------------------------------

    def judge(self, state: ResearchState) -> dict:
        started = state["started"]
        verdicts = dict(state.get("verdicts", {}))
        events: list[Event] = []
        tasks = {t["id"]: t for t in state["plan"]}

        for task_id, r in sorted(latest_results(state).items()):
            if task_id in verdicts and verdicts[task_id]["round"] == r["round"]:
                continue  # already judged this round
            if r["status"] == "failed":
                verdicts[task_id] = Verdict(round=r["round"], passed=False, score=0, feedback=f"worker failed: {r['error']}", judged_by="skipped")
                events.append(event(started, "judge", "skipped", "nothing to judge, worker failed", task_id))
                continue

            prompt = f"SUB-QUESTION: {tasks[task_id]['question']}\nANSWER:\n{r['answer']}"
            outcome = self._call(JUDGE_SYSTEM, prompt, CallMeta("judge", task_id, r["round"]))
            try:
                if not outcome.ok:
                    raise ValueError(outcome.attempts[-1].error)
                data = parse_json_object(str(outcome.value))
                score = max(1, min(5, int(data["score"])))
                # The code decides pass/fail from the score, not the model.
                verdict = Verdict(round=r["round"], passed=score >= self.settings.pass_score, score=score, feedback=str(data.get("feedback", "")), judged_by="llm")
            except (ValueError, KeyError, TypeError) as exc:
                verdict = heuristic_verdict(r["answer"] or "", r["round"])
                events.append(event(started, "judge", "fallback", f"judge reply unusable ({exc}); used rule-based check", task_id))
            verdicts[task_id] = verdict
            status = "pass" if verdict["passed"] else "reject"
            events.append(event(started, "judge", status, f"score {verdict['score']}/5: {verdict['feedback']}", task_id))
        return {"verdicts": verdicts, "events": events}

    def route_after_judge(self, state: ResearchState) -> list[Send] | str:
        """Send rejected answers back for another round, or move on to the report."""
        retries = []
        latest = latest_results(state)
        for task in state["plan"]:
            v, r = state["verdicts"][task["id"]], latest[task["id"]]
            if not v["passed"] and r["status"] == "ok" and r["round"] < self.settings.max_rounds:
                retries.append(
                    Send(
                        "worker",
                        WorkerInput(question=state["question"], started=state["started"], task=task, round=r["round"] + 1, feedback=v["feedback"]),
                    )
                )
        return retries or "synthesizer"

    # --- synthesizer -------------------------------------------------------

    def synthesizer(self, state: ResearchState) -> dict:
        started = state["started"]
        latest, verdicts = latest_results(state), state["verdicts"]
        passed = [t for t in state["plan"] if verdicts[t["id"]]["passed"]]
        missing = [t for t in state["plan"] if not verdicts[t["id"]]["passed"]]

        sections = "\n\n".join(f"## {i}. {t['question']}\n\n{latest[t['id']]['answer']}" for i, t in enumerate(passed, 1))
        events: list[Event] = []
        if passed:
            outcome = self._call(SYNTH_SYSTEM, f"QUESTION: {state['question']}\n\n{sections}", CallMeta("synthesizer"))
            if outcome.ok:
                summary = str(outcome.value)
            else:
                summary = "_Summary unavailable: the summary call failed. The completed sections are below._"
                events.append(event(started, "synthesizer", "fallback", "summary call failed; report built without it"))
        else:
            summary = "_No section passed review, so there is nothing reliable to report._"

        lines = [
            f"# Research report: {state['question']}",
            "",
            f"**Coverage:** {len(passed)} of {len(state['plan'])} sections passed review.",
            "",
            "## Summary",
            "",
            summary,
        ]
        if sections:
            lines += ["", sections]
        if missing:
            lines += ["", "## Not completed", ""]
            for t in missing:
                v, r = verdicts[t["id"]], latest[t["id"]]
                if r["status"] == "failed":
                    reason = f"worker failed after {r['tries']} tries ({r['error']})"
                else:
                    reason = f"did not pass review after {r['round']} round(s): {v['feedback']}"
                lines.append(f"- **{t['question']}**: {reason}")

        events.append(event(started, "synthesizer", "ok", f"report written ({len(passed)}/{len(state['plan'])} sections)"))
        return {"report": "\n".join(lines) + "\n", "events": events}
