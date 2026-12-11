import pytest

from research_agents.agents import heuristic_verdict, parse_json_object
from research_agents.run import parse_faults


def test_parses_json_even_with_chatter_around_it():
    assert parse_json_object('Sure! {"score": 4, "feedback": "ok"} Hope that helps.') == {"score": 4, "feedback": "ok"}


def test_no_json_raises():
    with pytest.raises(ValueError):
        parse_json_object("Looks great!")


def test_heuristic_judge():
    assert heuristic_verdict("x" * 150, 1)["passed"]
    assert not heuristic_verdict("Not sure.", 1)["passed"]


def test_fault_flags():
    assert parse_faults(["2:crash_once", "judge:broken"]) == {2: "crash_once", "judge": "broken"}
    with pytest.raises(SystemExit):
        parse_faults(["2:explode"])
