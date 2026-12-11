"""Wire the agents into a LangGraph graph.

    START -> planner --(one Send per sub-task, in parallel)--> worker
    worker -> judge
    judge  --(rejected answers, with feedback)--> worker   (up to max_rounds)
    judge  --(all passed or out of rounds)-------> synthesizer -> END

`Send` is LangGraph's way to start the same node several times with different
inputs. All workers started in the same step run at the same time, and the
judge waits until every one of them has finished.
"""

from __future__ import annotations

import time

from langgraph.graph import END, START, StateGraph

from .agents import Agents
from .llm import LLM
from .settings import Settings
from .state import ResearchState


def build_graph(llm: LLM, settings: Settings | None = None):
    agents = Agents(llm, settings or Settings())
    builder = StateGraph(ResearchState)
    builder.add_node("planner", agents.planner)
    builder.add_node("worker", agents.worker)
    builder.add_node("judge", agents.judge)
    builder.add_node("synthesizer", agents.synthesizer)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", agents.dispatch, ["worker"])
    builder.add_edge("worker", "judge")
    builder.add_conditional_edges("judge", agents.route_after_judge, ["worker", "synthesizer"])
    builder.add_edge("synthesizer", END)
    return builder.compile()


def run(question: str, llm: LLM, settings: Settings | None = None) -> ResearchState:
    graph = build_graph(llm, settings)
    return graph.invoke({"question": question, "started": time.perf_counter()})
