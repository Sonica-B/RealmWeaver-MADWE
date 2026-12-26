#!/usr/bin/env python
"""
System health check for MADWE.

Imports every core module and reports which ones fail, instead of checking that
files exist. Exits 1 when any core module fails, so automation sees the failure.
CUDA is reported but optional: the core service runs on CPU.
"""
import importlib
import json
import sys

CORE_MODULES = [
    "unity_bridge.communication",
    "unity_bridge.ipc_server",
    "agents.base_agent",
    "agents.environment_agent",
    "agents.multi_agent_coordinator",
    "wfc.hierarchical_wfc",
    "models.nwsg.graph_network",
]


def check_environment() -> int:
    results = {"python": sys.version.split()[0], "modules": {}}

    for name in CORE_MODULES:
        try:
            importlib.import_module(name)
            results["modules"][name] = "ok"
        except Exception as e:  # report every failure, not only the first
            results["modules"][name] = f"{type(e).__name__}: {e}"

    try:
        import torch
        results["cuda_available"] = torch.cuda.is_available()
    except ImportError as e:
        results["cuda_available"] = f"torch missing: {e}"

    failed = [m for m, status in results["modules"].items() if status != "ok"]
    results["overall_status"] = "FAILED" if failed else "OK"
    print(json.dumps(results, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(check_environment())
