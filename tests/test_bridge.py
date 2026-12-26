"""Unity bridge over a real local socket, and the coordinator end to end."""
import json
import socket
import struct
import time

import pytest

from agents.multi_agent_coordinator import MultiAgentCoordinator
from unity_bridge.ipc_server import MAX_FRAME_BYTES, UnityBridge, recv_frame, send_frame


@pytest.fixture
def bridge():
    b = UnityBridge(host="127.0.0.1", port=0)  # port 0: the OS picks a free port
    b.register_handler("echo", lambda m: {"type": "echo", "value": m.get("value")})
    b.start()
    yield b
    b.stop()


def connect(port):
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    sock.settimeout(10)
    return sock


def test_header_is_network_byte_order():
    # The Unity client reads a big-endian length, so 5 must arrive as 00 00 00 05
    a, b = socket.socketpair()
    send_frame(a, {"type": "x"})
    header = b.recv(4)
    assert header == struct.pack(">I", len(json.dumps({"type": "x"}).encode()))
    a.close(), b.close()


def test_round_trip(bridge):
    with connect(bridge.port) as sock:
        send_frame(sock, {"type": "echo", "value": 7, "request_id": "r1"})
        assert recv_frame(sock) == {"type": "echo", "value": 7, "request_id": "r1"}


def test_message_split_into_single_bytes_is_reassembled(bridge):
    data = json.dumps({"type": "echo", "value": "split"}).encode()
    with connect(bridge.port) as sock:
        for byte in struct.pack("!I", len(data)) + data:
            sock.sendall(bytes([byte]))
            time.sleep(0.001)
        assert recv_frame(sock)["value"] == "split"


def test_unknown_type_gets_an_error_reply(bridge):
    with connect(bridge.port) as sock:
        send_frame(sock, {"type": "nope"})
        assert recv_frame(sock)["type"] == "error"


def test_oversized_header_drops_the_client(bridge):
    with connect(bridge.port) as sock:
        sock.sendall(struct.pack("!I", MAX_FRAME_BYTES + 1))
        assert sock.recv(1) == b""  # server closed the connection, did not allocate


def test_unity_request_returns_a_generated_chunk():
    coordinator = MultiAgentCoordinator(bridge=UnityBridge(host="127.0.0.1", port=0))
    coordinator.start()
    try:
        with connect(coordinator.bridge.port) as sock:
            send_frame(sock, {"type": "generate_chunk", "position": [3, 4],
                              "biome": "desert", "request_id": "c1"})
            accepted = recv_frame(sock)
            assert accepted == {"type": "chunk_accepted", "position": [3, 4],
                                "biome": "desert", "request_id": "c1"}
            chunk = recv_frame(sock)
            assert chunk["type"] == "chunk_data" and chunk["request_id"] == "c1"
            assert chunk["position"] == [3, 4] and chunk["biome"] == "desert"
            assert len(chunk["tiles"]) == 32 and len(chunk["tiles"][0]) == 32
    finally:
        coordinator.shutdown()


def test_repeat_request_is_answered_from_the_cache():
    # Before the fix, the second request got chunk_accepted and then nothing
    coordinator = MultiAgentCoordinator(bridge=UnityBridge(host="127.0.0.1", port=0))
    coordinator.start()
    try:
        with connect(coordinator.bridge.port) as sock:
            answers = []
            for rid in ("first", "second"):
                send_frame(sock, {"type": "generate_chunk", "position": [3, 4], "request_id": rid})
                assert recv_frame(sock)["type"] == "chunk_accepted"
                answers.append(recv_frame(sock))
            assert [a["type"] for a in answers] == ["chunk_data", "chunk_data"]
            assert [a["request_id"] for a in answers] == ["first", "second"]
            assert [a["cached"] for a in answers] == [False, True]
            assert answers[0]["tiles"] == answers[1]["tiles"]
    finally:
        coordinator.shutdown()


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError])
def test_failed_generation_returns_an_error(error_type):
    # Before the fix, only RuntimeError was answered; any other error left the request hanging
    coordinator = MultiAgentCoordinator(bridge=UnityBridge(host="127.0.0.1", port=0))
    coordinator.start()

    def no_layout(request):
        raise error_type("WFC found no valid layout")

    coordinator.agents["env_agent_01"]._generate_chunk = no_layout
    try:
        with connect(coordinator.bridge.port) as sock:
            send_frame(sock, {"type": "generate_chunk", "position": [0, 0], "request_id": "f1"})
            assert recv_frame(sock)["type"] == "chunk_accepted"
            error = recv_frame(sock)
            assert error["type"] == "error" and error["request_id"] == "f1"
            assert "no valid layout" in error["message"]
    finally:
        coordinator.shutdown()


def test_burst_beyond_queue_capacity_answers_every_request():
    # Before the fix, a burst of 1,500 requests got 1,500 chunk_accepted but only
    # 1,001 answers: requests dropped by a full queue were never answered
    coordinator = MultiAgentCoordinator({"agent_queue_size": 5},
                                        bridge=UnityBridge(host="127.0.0.1", port=0))
    coordinator.start()
    agent = coordinator.agents["env_agent_01"]
    generate = agent._generate_chunk

    def slow_generate(request):  # keep the agent busy so the queue fills
        time.sleep(0.02)
        return generate(request)

    agent._generate_chunk = slow_generate
    n = 40
    try:
        with connect(coordinator.bridge.port) as sock:
            for i in range(n):
                send_frame(sock, {"type": "generate_chunk", "position": [i, 0], "request_id": f"r{i}"})
            seen = {}
            while sum(len(v) for v in seen.values()) < 2 * n:
                frame = recv_frame(sock)
                seen.setdefault(frame["request_id"], []).append(frame["type"])
        assert len(seen) == n
        for types in seen.values():
            assert types[0] == "chunk_accepted" and types[1] in ("chunk_data", "error")
            assert len(types) == 2  # exactly one answer per request
        answers = [types[1] for types in seen.values()]
        assert "error" in answers  # the queue did fill, so some requests were refused
        assert "chunk_data" in answers
    finally:
        coordinator.shutdown()


def test_bridge_survives_a_frame_that_crashes_the_parser():
    # Deeply nested JSON makes json.loads raise RecursionError. Before the fix
    # this ended the only server thread, and the next client got no answer.
    coordinator = MultiAgentCoordinator(bridge=UnityBridge(host="127.0.0.1", port=0))
    coordinator.bridge.register_handler("echo", lambda m: {"type": "echo"})
    coordinator.start()
    try:
        nested = ("[" * 100_000 + "]" * 100_000).encode()
        with connect(coordinator.bridge.port) as sock:
            sock.sendall(struct.pack("!I", len(nested)) + nested)
            assert sock.recv(1) == b""  # only this client is dropped
        with connect(coordinator.bridge.port) as sock:
            send_frame(sock, {"type": "echo"})
            assert recv_frame(sock)["type"] == "echo"
        assert coordinator.get_system_status()["bridge_alive"]
    finally:
        coordinator.shutdown()


def test_status_reports_a_dead_bridge():
    coordinator = MultiAgentCoordinator(bridge=UnityBridge(host="127.0.0.1", port=0))
    coordinator.start()
    try:
        assert coordinator.get_system_status()["healthy"]
        coordinator.bridge.stop()
        status = coordinator.get_system_status()
        assert not status["bridge_alive"] and not status["healthy"]
    finally:
        coordinator.shutdown()


@pytest.mark.parametrize("bad", [
    {"position": [1], "biome": "forest"},
    {"position": [1, "2"], "biome": "forest"},
    {"position": [10**9, 0], "biome": "forest"},
    {"position": [1, 2], "biome": "../../etc"},
])
def test_bad_unity_request_is_rejected(bad):
    coordinator = MultiAgentCoordinator(bridge=UnityBridge(host="127.0.0.1", port=0))
    coordinator.start()
    try:
        with connect(coordinator.bridge.port) as sock:
            send_frame(sock, {"type": "generate_chunk", **bad})
            assert recv_frame(sock)["type"] == "error"
    finally:
        coordinator.shutdown()
