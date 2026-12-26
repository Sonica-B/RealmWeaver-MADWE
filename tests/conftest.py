"""Shared fixtures. Install the package first: pip install -e ."""
import time

import pytest

from agents.base_agent import AgentConfig, BaseAgent
from unity_bridge.communication import MessageRouter


@pytest.fixture(autouse=True)
def no_real_model_key(monkeypatch):
    """Tests must never reach OpenRouter with a real key from the environment"""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)


@pytest.fixture
def router():
    r = MessageRouter(num_workers=4)
    yield r
    r.shutdown()


class RecordingAgent(BaseAgent):
    """Agent that records every message it handles, for tests"""

    def __init__(self, agent_id, router):
        self.received = []
        self.events = []
        super().__init__(AgentConfig(agent_id=agent_id, agent_type="test"), router)

    def _initialize(self):
        pass

    def handle_command(self, message):
        self.received.append(message)

    def handle_query(self, message):
        self.received.append(message)

    def handle_event(self, message):
        self.events.append(message)


def wait_until(condition, timeout=5.0):
    """Poll condition() until it is true; fail the test after timeout seconds"""
    end = time.time() + timeout
    while time.time() < end:
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError(f"condition not met within {timeout}s")
