"""
Entry point for the MADWE multi-agent system.

Starts the environment agent and the Unity bridge, then runs until Ctrl+C.
Bridge host and port come from MADWE_BRIDGE_HOST and MADWE_BRIDGE_PORT (default 5005).

    pip install -e .
    python src/run_madwe.py
"""

import logging

from agents.multi_agent_coordinator import run_multi_agent_system

MADWE_CONFIG = {
    "environment_agent": {
        "chunk_size": (32, 32),
        "max_active_chunks": 100,
    },
}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    run_multi_agent_system(MADWE_CONFIG)
