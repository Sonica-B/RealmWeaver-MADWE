"""
Multi-Agent Coordinator for MADWE

Owns the message router, starts the agents, and connects them to the Unity bridge:
- a "generate_chunk" request from Unity becomes a command to the environment agent;
- every "chunk_generated" event goes back to Unity as a "chunk_data" message.

Only the environment agent runs today. The asset, character and narrative agents are
not started here until they pass their own tests.
"""

import logging
import time
from typing import Any, Dict, Optional

from agents.base_agent import AgentConfig, AgentState, BaseAgent
from agents.environment_agent import EnvironmentAgent
from unity_bridge.communication import Message, MessageRouter, MessageType
from unity_bridge.ipc_server import UnityBridge

logger = logging.getLogger(__name__)

ENV_AGENT_ID = "env_agent_01"
COORDINATOR_ID = "coordinator"
MAX_CHUNK_COORD = 100_000  # bound on chunk coordinates accepted from outside


class MultiAgentCoordinator:
    """Starts, connects and stops the agents"""

    def __init__(self, config: Optional[Dict[str, Any]] = None,
                 bridge: Optional[UnityBridge] = None):
        self.config = config or {}
        self.router = MessageRouter(num_workers=self.config.get("router_workers", 4))
        self.bridge = bridge
        self.agents: Dict[str, BaseAgent] = {}
        self.start_time: Optional[float] = None

    def start(self):
        env_agent = EnvironmentAgent(
            AgentConfig(agent_id=ENV_AGENT_ID, agent_type="environment",
                        queue_size=self.config.get("agent_queue_size", 1000),
                        custom_config=dict(self.config.get("environment_agent", {}))),
            self.router,
        )
        self.agents[env_agent.agent_id] = env_agent
        self.router.subscribe_event("chunk_generated", COORDINATOR_ID, self._forward_chunk)
        self.router.subscribe_event("chunk_failed", COORDINATOR_ID, self._forward_failure)

        if self.bridge is not None:
            self.bridge.register_handler("generate_chunk", self._on_unity_chunk_request)
            self.bridge.start()

        for agent in self.agents.values():
            agent.start()
        self.start_time = time.time()
        logger.info("Coordinator started %d agent(s)", len(self.agents))

    def request_chunk(self, position, biome: str = "forest", request_id: Optional[str] = None) -> bool:
        """Ask the environment agent for the chunk at position. The answer comes back
        as a chunk_generated or chunk_failed event carrying the same request_id.
        Returns False when the agent's queue is full and the request was dropped."""
        return self.router.route_message(Message(
            sender_id=COORDINATOR_ID,
            recipient_id=ENV_AGENT_ID,
            message_type=MessageType.COMMAND,
            payload={"command": "generate_chunk", "position": tuple(position), "biome": biome,
                     "request_id": request_id},
        ))

    def _on_unity_chunk_request(self, message: Dict[str, Any]) -> None:
        """Bridge handler. Validates outside input before it reaches an agent.
        Sends chunk_accepted before routing the request, so it always arrives
        before the chunk_data or error that answers it."""
        position = message.get("position")
        biome = message.get("biome", "forest")
        if (not isinstance(position, list) or len(position) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool) for v in position)
                or not all(abs(v) <= MAX_CHUNK_COORD for v in position)):
            raise ValueError(f"position must be [x, y] with integers up to {MAX_CHUNK_COORD} in size")
        if biome not in EnvironmentAgent.BIOMES:
            raise ValueError(f"biome must be one of {list(EnvironmentAgent.BIOMES)}")
        request_id = message.get("request_id")
        assert self.bridge is not None  # this handler is registered only with a bridge
        self.bridge.send_message({"type": "chunk_accepted", "position": position,
                                  "biome": biome, "request_id": request_id})
        if not self.request_chunk(position, biome, request_id):
            # The agent's queue is full. Answer now, so the request is not left hanging.
            self.bridge.send_message({"type": "error", "message": "server busy: request queue full, retry later",
                                      "position": position, "request_id": request_id})
        return None

    def _forward_chunk(self, message: Message):
        if self.bridge is not None:
            data = message.payload.get("event_data", {})
            self.bridge.send_message({"type": "chunk_data", **data,
                                      "position": list(data.get("position", ()))})

    def _forward_failure(self, message: Message):
        if self.bridge is not None:
            data = message.payload.get("event_data", {})
            self.bridge.send_message({"type": "error", "message": data.get("error", "generation failed"),
                                      "position": list(data.get("position", ())),
                                      "request_id": data.get("request_id")})

    def get_system_status(self) -> Dict[str, Any]:
        stats = {agent_id: agent.get_stats() for agent_id, agent in self.agents.items()}
        bridge_alive = self.bridge is None or self.bridge.is_alive()
        return {
            "uptime_s": time.time() - self.start_time if self.start_time else 0.0,
            "agents": stats,
            "bridge_alive": bridge_alive,
            "healthy": bridge_alive and all(a.state == AgentState.RUNNING for a in self.agents.values()),
            "unity_connected": bool(self.bridge and self.bridge.is_connected),
        }

    def shutdown(self):
        for agent in self.agents.values():
            agent.stop()
        if self.bridge is not None:
            self.bridge.stop()
        self.router.shutdown()
        logger.info("Coordinator stopped")


def run_multi_agent_system(config: Optional[Dict[str, Any]] = None,
                           run_seconds: Optional[float] = None,
                           with_bridge: bool = True) -> None:
    """Run until Ctrl+C, or for run_seconds when given. Logs status every 30 s."""
    coordinator = MultiAgentCoordinator(config, UnityBridge() if with_bridge else None)
    coordinator.start()
    deadline = time.time() + run_seconds if run_seconds is not None else None
    last_status = 0.0
    try:
        while deadline is None or time.time() < deadline:
            if time.time() - last_status >= 30:
                logger.info("System status: %s", coordinator.get_system_status())
                last_status = time.time()
            time.sleep(0.2)
    except KeyboardInterrupt:
        logger.info("Shutdown requested")
    finally:
        coordinator.shutdown()
