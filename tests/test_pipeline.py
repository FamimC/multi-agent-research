import time

from research_agents.graph import build_graph, run
from research_agents.llm import FakeLLM


def statuses(state, node, task_id=None):
    return [e["status"] for e in state["events"] if e["node"] == node and (task_id is None or e["task_id"] == task_id)]


def test_happy_path(fast):
    state = run("What is RAG?", FakeLLM(), fast)
    assert len(state["plan"]) == 3
    assert "3 of 3 sections passed" in state["report"]
    assert "Not completed" not in state["report"]


def test_workers_run_in_parallel(fast):
    start = time.perf_counter()
    run("q", FakeLLM(work_seconds=0.3), fast)
    # Three 0.3s workers in a row would take 0.9s; in parallel about 0.3s.
    assert time.perf_counter() - start < 0.7


def test_crash_once_is_recovered_by_retry(fast):
    state = run("q", FakeLLM(faults={2: "crash_once"}), fast)
    assert "retry" in statuses(state, "worker", 2)
    assert "3 of 3 sections passed" in state["report"]


def test_timeout_once_is_recovered_by_retry(fast):
    state = run("q", FakeLLM(faults={3: "timeout_once"}, hang_seconds=0.5), fast)
    assert any("CallTimedOut" in e["detail"] for e in state["events"])
    assert "3 of 3 sections passed" in state["report"]


def test_permanent_failure_degrades_gracefully(fast):
    state = run("q", FakeLLM(faults={2: "crash_always"}), fast)
    assert "failed" in statuses(state, "worker", 2)
    assert "2 of 3 sections passed" in state["report"]
    assert "worker failed after 3 tries" in state["report"]


def test_judge_feedback_reaches_the_retry(fast):
    llm = FakeLLM(faults={1: "bad_once"})
    state = run("q", llm, fast)
    assert "reject" in statuses(state, "judge", 1)
    retry_prompts = [p for meta, p in llm.calls if meta.role == "worker" and meta.task_id == 1 and meta.round == 2]
    assert retry_prompts and "REVIEWER FEEDBACK" in retry_prompts[0]
    assert "3 of 3 sections passed" in state["report"]


def test_retry_rounds_are_capped(fast):
    llm = FakeLLM(faults={1: "bad_always"})
    state = run("q", llm, fast)
    rounds = {meta.round for meta, _ in llm.calls if meta.role == "worker" and meta.task_id == 1}
    assert rounds == {1, 2}  # max_rounds = 2, so no third round
    assert "did not pass review after 2 round(s)" in state["report"]


def test_broken_judge_falls_back_to_rule_based_check(fast):
    state = run("q", FakeLLM(faults={"judge": "broken"}), fast)
    assert statuses(state, "judge").count("fallback") == 3
    assert all(v["judged_by"] == "fallback" for v in state["verdicts"].values())


def test_broken_planner_falls_back_to_one_task(fast):
    state = run("Original question?", FakeLLM(faults={"planner": "broken"}), fast)
    assert state["plan"] == [{"id": 1, "question": "Original question?"}]
    assert "1 of 1 sections passed" in state["report"]


def test_graph_diagram_shows_every_agent():
    diagram = build_graph(FakeLLM()).get_graph().draw_mermaid()
    for node in ("planner", "worker", "judge", "synthesizer"):
        assert node in diagram
