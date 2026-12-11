import time

from research_agents.reliability import call_with_retries


def test_succeeds_first_time():
    out = call_with_retries(lambda: "hi", max_tries=3, backoff_seconds=0, timeout=1)
    assert out.ok and out.value == "hi" and len(out.attempts) == 1


def test_retries_then_succeeds():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("blip")
        return "done"

    out = call_with_retries(flaky, max_tries=3, backoff_seconds=0, timeout=1)
    assert out.ok and out.value == "done" and len(out.attempts) == 3


def test_backoff_doubles_each_time():
    waits = []

    def always_fails():
        raise RuntimeError("down")

    out = call_with_retries(always_fails, max_tries=4, backoff_seconds=0.5, timeout=1, sleep=waits.append)
    assert not out.ok
    assert waits == [0.5, 1.0, 2.0]  # no wait after the last try


def test_timeout_counts_as_a_failed_try():
    out = call_with_retries(lambda: time.sleep(0.5), max_tries=1, backoff_seconds=0, timeout=0.05)
    assert not out.ok and "CallTimedOut" in out.attempts[0].error
