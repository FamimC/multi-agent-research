"""Command-line entry point.

    # Real run with Claude (needs ANTHROPIC_API_KEY in .env)
    python -m research_agents.run "How are heat pumps changing home heating in Ireland?"

    # Fake model, no API key, with deliberate failures
    python -m research_agents.run "Any question" --fake --fail 2:crash_once --fail 3:bad_once

    # Run every failure scenario one after another
    python -m research_agents.run --demo

    # Print the graph as a Mermaid diagram
    python -m research_agents.run --diagram
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from .graph import build_graph, run
from .llm import WORKER_FAULTS, AnthropicLLM, FakeLLM
from .settings import Settings

# Short timeouts so the fake demo's "hang" faults finish quickly.
DEMO_SETTINGS = Settings(call_timeout_seconds=1.0, backoff_seconds=0.2, max_tries=3, max_rounds=2)

SCENARIOS = [
    ("Everything works", {}),
    ("Worker 2 crashes once, then recovers on retry", {2: "crash_once"}),
    ("Worker 3 hangs once, times out, then recovers", {3: "timeout_once"}),
    ("Worker 1 gives a poor answer; the judge sends it back with feedback", {1: "bad_once"}),
    ("Worker 2 is down for good; the report says what is missing", {2: "crash_always"}),
    ("The judge returns nonsense; a rule-based check takes over", {"judge": "broken"}),
    ("The planner returns nonsense; the whole question becomes one task", {"planner": "broken"}),
]

ICONS = {"ok": "[ok]   ", "pass": "[pass] ", "retry": "[retry]", "reject": "[back] ", "failed": "[FAIL] ",
         "fallback": "[fallbk]", "skipped": "[skip] "}


def parse_faults(items: list[str]) -> dict:
    faults: dict = {}
    for item in items:
        target, _, mode = item.partition(":")
        if target in ("planner", "judge"):
            if mode != "broken":
                raise SystemExit(f"{target} only supports 'broken', got '{mode}'")
            faults[target] = mode
        else:
            if mode not in WORKER_FAULTS:
                raise SystemExit(f"unknown fault '{mode}'. Choose from: {', '.join(sorted(WORKER_FAULTS))}")
            faults[int(target)] = mode
    return faults


def print_timeline(state) -> None:
    print("Timeline")
    print("--------")
    # Parallel workers finish in any order, so sort by time (stable: ties keep their order).
    for e in sorted(state["events"], key=lambda e: e["t"]):
        who = e["node"] + (f" {e['task_id']}" if e["task_id"] is not None else "")
        print(f"{e['t']:6.2f}s  {ICONS.get(e['status'], e['status']):8} {who:<13} {e['detail']}")


def run_demo() -> None:
    for title, faults in SCENARIOS:
        print("=" * 78)
        print(f"SCENARIO: {title}")
        print("=" * 78)
        start = time.perf_counter()
        state = run("How is AI changing customer support?", FakeLLM(faults=faults, hang_seconds=1.5), DEMO_SETTINGS)
        print_timeline(state)
        print()
        print(state["report"].split("## Summary")[0].strip().splitlines()[-1])  # the coverage line
        if "## Not completed" in state["report"]:
            print(state["report"].split("## Not completed", 1)[1].strip())
        print(f"(finished in {time.perf_counter() - start:.2f}s)\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Multi-agent research pipeline built with LangGraph.")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--fake", action="store_true", help="use the fake model (no API key needed)")
    parser.add_argument("--fail", action="append", default=[], metavar="TARGET:FAULT",
                        help="inject a failure, e.g. 2:crash_once, 3:timeout_once, 1:bad_always, judge:broken")
    parser.add_argument("--demo", action="store_true", help="run every failure scenario")
    parser.add_argument("--diagram", action="store_true", help="print the graph as Mermaid")
    args = parser.parse_args(argv)

    if args.diagram:
        print(build_graph(FakeLLM()).get_graph().draw_mermaid())
        return
    if args.demo:
        run_demo()
        return
    if not args.question:
        parser.error("give a question, or use --demo / --diagram")

    if args.fake or args.fail:
        llm, settings = FakeLLM(faults=parse_faults(args.fail), hang_seconds=1.5), DEMO_SETTINGS
    else:
        from dotenv import load_dotenv

        load_dotenv()
        if not os.getenv("ANTHROPIC_API_KEY"):
            sys.exit("No ANTHROPIC_API_KEY found. Add it to .env, or try --fake / --demo.")
        settings = Settings()
        llm = AnthropicLLM(settings.model, timeout_seconds=settings.call_timeout_seconds)

    state = run(args.question, llm, settings)
    print_timeline(state)
    print()
    print(state["report"])


if __name__ == "__main__":
    main()
