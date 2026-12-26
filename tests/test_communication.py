"""Message queue and router behaviour. Each test fails on a bug fixed on 2026-12-25."""
import time

import pytest

import unity_bridge.communication as communication
from unity_bridge.communication import (
    Message, MessagePriority, MessageQueue, MessageType,
)

from conftest import RecordingAgent, wait_until


def msg(priority=MessagePriority.NORMAL, **payload):
    return Message(sender_id="t", recipient_id="r", message_type=MessageType.COMMAND,
                   priority=priority, payload=payload)


def test_equal_priority_is_first_in_first_out(monkeypatch):
    # Pin the clock: equal timestamps are common with Windows' ~15 ms clock tick,
    # and a timestamp tie-breaker then loses first-in, first-out order
    monkeypatch.setattr(communication.time, "time", lambda: 1000.0)
    q = MessageQueue(max_size=2000)
    for i in range(1000):
        q.put(msg(i=i))
    assert [q.get(timeout=0).payload["i"] for _ in range(1000)] == list(range(1000))


def test_more_urgent_first():
    q = MessageQueue()
    for p in (MessagePriority.LOW, MessagePriority.CRITICAL, MessagePriority.NORMAL,
              MessagePriority.HIGH, MessagePriority.BACKGROUND):
        q.put(msg(p, name=p.name))
    assert [q.get(timeout=0).payload["name"] for _ in range(5)] == [
        "CRITICAL", "HIGH", "NORMAL", "LOW", "BACKGROUND"]


def test_full_queue_evicts_least_urgent_not_most_urgent():
    q = MessageQueue(max_size=3)
    for p in (MessagePriority.CRITICAL, MessagePriority.NORMAL, MessagePriority.LOW):
        q.put(msg(p, name=p.name))
    assert q.put(msg(MessagePriority.HIGH, name="HIGH"))  # evicts LOW
    assert not q.put(msg(MessagePriority.BACKGROUND, name="BACKGROUND"))  # less urgent than all
    names = [q.get(timeout=0).payload["name"] for _ in range(3)]
    assert names == ["CRITICAL", "HIGH", "NORMAL"]
    assert q.get_stats()["dropped_messages"] == 2


def test_expired_message_is_dropped():
    q = MessageQueue()
    old = msg(name="old")
    old.ttl = 0.0
    old.timestamp = time.time() - 1
    q.put(old)
    q.put(msg(name="new"))
    assert q.get(timeout=0).payload["name"] == "new"
    assert q.get(timeout=0) is None


def test_from_json_rejects_unknown_type():
    with pytest.raises(ValueError):
        Message.from_json('{"message_type": "NOT_A_TYPE"}')


def test_direct_message_arrives_quickly(router):
    # Before the fix an idle agent waited up to 0.1 s on a shared broadcast queue
    # before it looked at its own queue again, so 5 round trips took about 0.5 s
    a, b = RecordingAgent("a", router), RecordingAgent("b", router)
    a.start(), b.start()
    time.sleep(0.2)  # let both agents go idle
    start = time.perf_counter()
    for i in range(5):
        a.send_message("b", MessageType.COMMAND, {"x": i})
        wait_until(lambda: len(b.received) == i + 1, timeout=1.0)
        time.sleep(0.02)  # idle again before the next message
    assert time.perf_counter() - start < 0.25 + 5 * 0.02
    a.stop(), b.stop()


def test_event_reaches_every_subscriber_including_patterns(router):
    agents = [RecordingAgent(f"e{i}", router) for i in range(3)]
    for agent in agents:
        agent.subscribe_event("world.tick")
        agent.start()
    agents[0].subscribe_event("world.*")
    agents[1].emit_event("world.tick", {})
    wait_until(lambda: [len(a.events) for a in agents] == [2, 1, 1])
    for agent in agents:
        agent.stop()


def test_broadcast_reaches_every_other_agent(router):
    agents = [RecordingAgent(f"b{i}", router) for i in range(3)]
    for agent in agents:
        agent._message_handlers[MessageType.BROADCAST] = agent.handle_command
        agent.start()
    agents[0].broadcast({"hello": True})
    wait_until(lambda: [len(a.received) for a in agents] == [0, 1, 1])
    for agent in agents:
        agent.stop()
