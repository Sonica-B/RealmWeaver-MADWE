# Simulated and unverified artifacts from July 2025

Nothing in this folder is a measurement. It is kept, not deleted, so the record
shows what was shown before and why it was withdrawn (audit check #1, 2026-12-25).

| File | What it is | Why it is here |
|---|---|---|
| `performance.py` | Performance monitor with `simulate_metrics()` | Draws FPS, frame time, HCS, IDI and coherence from `np.random.normal` around hand-picked means |
| `performance_log.json` | 100 rows written by `simulate_metrics()` | The "Evaluation Results" chart in the project deck was drawn from this file |
| `training_status.json` | Says forest, desert and cyberpunk LoRAs are trained | The checkpoint folders it names are empty, and no code in the repo writes this file |
| `run_agent_test.py` | Test wrapper | Slows `time.sleep` and turns a failing test run into exit code 0 |
| `test_agent_patch.py` | Test patch | Monkeypatches `time.sleep` so timing tests pass |
| `test_unity_bridge.py` | Bridge "test" plus two pasted scripts | Hardcodes a 35 ms latency and a 24.5 FPS value |

Do not cite any number from these files. Real checks live in `tests/`.
