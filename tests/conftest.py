import pytest

from research_agents.settings import Settings


@pytest.fixture
def fast():
    """Tiny timeouts and backoff so failure tests run in well under a second."""
    return Settings(call_timeout_seconds=0.2, backoff_seconds=0.01, max_tries=3, max_rounds=2)
