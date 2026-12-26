"""Environment agent: real WFC chunks, every priority processed, input checked."""
import pytest

from agents.base_agent import AgentConfig
from agents.environment_agent import TILE_SETS, EnvironmentAgent
from unity_bridge.communication import Message, MessageType

from conftest import wait_until


@pytest.fixture
def env_agent(router):
    agent = EnvironmentAgent(
        AgentConfig(agent_id="env", agent_type="environment",
                    custom_config={"max_active_chunks": 3}),
        router)
    agent.start()
    yield agent
    agent.stop()


def command(position, biome="forest", priority=None):
    payload = {"command": "generate_chunk", "position": position, "biome": biome}
    if priority is not None:
        payload["priority"] = priority
    return Message(sender_id="test", recipient_id="env",
                   message_type=MessageType.COMMAND, payload=payload)


def edges_match(tiles, biome):
    edges = {t.id: t.edges for t in TILE_SETS[biome]()}
    h, w = len(tiles), len(tiles[0])
    return all(
        (x + 1 >= w or edges[tiles[y][x]]["E"] == edges[tiles[y][x + 1]]["W"]) and
        (y + 1 >= h or edges[tiles[y][x]]["S"] == edges[tiles[y + 1][x]]["N"])
        for y in range(h) for x in range(w))


def test_caller_config_overrides_defaults(env_agent):
    assert env_agent.config.custom_config["max_active_chunks"] == 3
    assert env_agent.config.custom_config["chunk_size"] == (32, 32)


def test_default_priority_request_is_generated(router, env_agent):
    # Before the fix, priority 2 (the default) was queued and never generated
    router.route_message(command((0, 0)))
    wait_until(lambda: "chunk_0_0" in env_agent.world_state)


@pytest.mark.parametrize("biome", list(TILE_SETS))
def test_chunk_is_real_wfc_output(router, env_agent, biome):
    router.route_message(command((5, 5), biome))
    wait_until(lambda: "chunk_5_5" in env_agent.world_state)
    chunk = env_agent.world_state["chunk_5_5"]
    assert (len(chunk.tiles), len(chunk.tiles[0])) == (32, 32)
    assert edges_match(chunk.tiles, biome)


def test_unknown_biome_is_rejected(router, env_agent):
    router.route_message(command((1, 1), "dungeon"))
    router.route_message(command((2, 2)))
    wait_until(lambda: "chunk_2_2" in env_agent.world_state)
    assert "chunk_1_1" not in env_agent.world_state


def test_unknown_biome_is_answered_with_chunk_failed(router, env_agent):
    # Before the fix, the request was dropped and its caller waited forever
    failures = []
    router.subscribe_event("chunk_failed", "test", failures.append)
    message = command((1, 1), "dungeon")
    message.payload["request_id"] = "r1"
    router.route_message(message)
    wait_until(lambda: failures)
    assert failures[0].payload["event_data"]["request_id"] == "r1"


def test_chunk_cache_is_capped(router, env_agent):
    for i in range(5):
        router.route_message(command((i, 0)))
    wait_until(lambda: env_agent.chunks_generated == 5)
    assert list(env_agent.world_state) == ["chunk_2_0", "chunk_3_0", "chunk_4_0"]


def test_west_neighbour_seam_matches(router, env_agent):
    router.route_message(command((0, 0)))
    router.route_message(command((1, 0)))
    wait_until(lambda: "chunk_1_0" in env_agent.world_state)
    left = env_agent.world_state["chunk_0_0"].tiles
    right = env_agent.world_state["chunk_1_0"].tiles
    edges = {t.id: t.edges for t in TILE_SETS["forest"]()}
    assert all(edges[left[y][-1]]["E"] == edges[right[y][0]]["W"] for y in range(32))
