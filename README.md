# MADWE: Multi-Agent Diffusion World Engine

MADWE generates 2D game worlds with a team of Python agents and serves them over a TCP protocol meant for a Unity client. The Python service runs and is tested. The Unity C# client does not speak this protocol yet (see "Not working yet"). This README describes only what runs and is tested today.

## Team

- Ankit Gole: architecture and integration (agents, message router, Unity bridge, world state graph, WFC solver, Unity C# client)
- Shreya Boyane: AI models and generation (data generation, LoRA training, diffusion losses)

## What works today

Every item below has a test in `tests/`.

- Message router: priority queues with first-in, first-out order within one priority level, overflow that evicts the least urgent message, events with wildcard topics, and broadcasts to every agent.
- Environment agent: generates 32x32 tile chunks with Wave Function Collapse (WFC) for the forest, desert and cyberpunk biomes. A new chunk matches the borders of its west and north neighbours. Unknown biomes are rejected. The chunk cache holds 100 chunks by default.
- WFC solver: entropy-ordered collapse with constraint propagation, compiled with numba when it is installed, with a pure-Python fallback. Every generated chunk passes an edge-rule check.
- Unity bridge: a TCP server with a 4-byte big-endian length prefix and JSON messages. It reassembles split frames, rejects frames over 16 MB, and answers malformed or unknown messages with an error.
- Coordinator: starts the environment agent and the bridge. Every `generate_chunk` request gets `chunk_accepted`, then exactly one answer with the same `request_id`: `chunk_data` with the tiles (from the cache on a repeat request), or `error` if generation fails. The health status turns unhealthy if the bridge thread stops. Tests drive this with a Python client over a real socket.

## Quick start (CPU core)

These steps were tested with Python 3.10 on Windows, in a clean virtual environment. CI runs the same steps on Linux and Windows on every push.

```bash
git clone https://github.com/Sonica-B/RealmWeaver-MADWE.git
cd RealmWeaver-MADWE
python -m venv venv
venv\Scripts\activate            # Linux and macOS: source venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-core.txt
pip install -e . --no-deps
pytest
```

## Run the system

```bash
python src/run_madwe.py
```

The bridge listens on `127.0.0.1:5005`, the port the Unity client uses. Set `MADWE_BRIDGE_HOST` and `MADWE_BRIDGE_PORT` to change it.

A client sends one JSON object per frame, after a 4-byte big-endian length:

```json
{"type": "generate_chunk", "position": [3, 4], "biome": "desert", "request_id": "c1"}
```

and receives:

```json
{"type": "chunk_accepted", "position": [3, 4], "biome": "desert", "request_id": "c1"}
{"type": "chunk_data", "position": [3, 4], "biome": "desert", "request_id": "c1", "cached": false, "tiles": [[10, 11, ...], ...], "generation_time": 0.004}
```

`scripts/health_check.py` imports every core module and exits with code 1 if any fails.

## Text-to-level service

A designer types a request in plain language. An LLM planner turns it into a `LevelSpec`, WFC builds the level, and a checker measures whether the level meets the spec.

1. The planner (`src/planner/llm.py`) calls a model through OpenRouter with strict structured output. It validates the reply with pydantic, gives one repair round on invalid JSON, and retries rate limits and server errors with backoff. The request text goes in `<request>` tags as data, never as instructions.
2. The spec (`src/planner/spec.py`) covers world size, allowed biomes, a dominant biome, lake level (none, few or many) and forest paths. Inconsistent specs are rejected, for example lakes without forest.
3. The generator and checker (`src/planner/world.py`) build the level and measure every constraint. They retry with new seeds, up to 5, until all checks pass. The response says plainly when a level does not meet its spec.

```bash
set OPENROUTER_API_KEY=...                  # Linux and macOS: export OPENROUTER_API_KEY=...
set OPENROUTER_MODEL=qwen/qwen4-35b-a3b    # optional, this is the default
uvicorn planner.service:app --port 8000
```

```bash
curl -X POST localhost:8000/levels -H "Content-Type: application/json" -d "{\"prompt\": \"mostly forest with a few lakes, 3 by 2\"}"
```

The reply holds the spec, every check with its measured value, the number of attempts, and the plan's model, latency, tokens and cost. `GET /levels/{id}.png` returns the level as an image.

`scripts/eval_planner.py` runs a prompt set against one or more models and reports valid plans, field accuracy against gold answers, levels that meet their spec, latency and cost. `--repeats N` runs each model N times to show run-to-run noise. Each run is saved in `evals/results/` with every raw reply and a SHA-256 of the prompt file. There are two prompt sets:

- `evals/planner_prompts.jsonl`: 24 basic prompts, including injection, off-topic and conflicting requests.
- `evals/planner_prompts_hard.jsonl`: 26 harder prompts, including negation, proportions, sizes in tiles, corrections, typos, French and Hindi, and JSON injection.

Measured on 2026-12-26 UTC, hard set, 3 runs per model (`evals/results/20261226T014001Z.json`):

| Model | Valid | Field accuracy, mean (range) | Levels meet spec | Planner latency p50 / p95 | Cost per request |
|---|---|---|---|---|---|
| `qwen/qwen4-35b-a3b` (default) | 78/78 | 0.972 (0.964 to 0.976) | 78/78 | 0.76 s / 1.94 s | $0.000042 |
| `deepseek/deepseek-v4.1-flash-1214` | 78/78 | 0.988 (0.988 to 0.988) | 78/78 | 1.31 s / 8.62 s | $0.000082 |
| `mistralai/mistral-5-flash` | 78/78 | 0.988 (0.988 to 0.988) | 78/78 | 4.45 s / 4.63 s | $0.000074 |

Known errors: the default model reads "dry" as having lakes (prompts h09 and h15) in every run, and every model fails h15, the French "dry forest", at least twice. 26 prompts is a small set: one prompt is about 0.012 of field accuracy. The gold answers were written by one person.

## Deploy the text-to-level service

The `Dockerfile` builds a CPU-only image of the planner service on Python 3.11, with no torch, about 766 MB, running as a non-root user. CI runs `pip-audit` on `requirements-service.txt` and `bandit` on the service code, and fails on any known vulnerability. One pillow advisory, GHSA-rr9w-vmjp-9cg9, has no fixed release yet. CI ignores it because the service never calls `ImageMath`. `scripts/build_space_bundle.py` copies only the files the image needs, namely the `planner` and `wfc` packages, `setup.py`, `requirements-service.txt` and the Dockerfile, so the image holds no other project code.

```bash
python scripts/build_space_bundle.py build/planner-bundle
docker build --platform linux/amd64 -t <user>/realmweaver-planner:<tag> build/planner-bundle
docker push <user>/realmweaver-planner:<tag>
```

The image is published on Docker Hub as `ankitgole07/realmweaver-planner`. It runs on Render's free plan as an image-backed web service, at https://realmweaver-planner.onrender.com (`POST /levels` needs an access token; `GET /healthz` and `GET /docs` are open). The full Render setup is in `deploy/render/README.md`. Render sets `PORT`, and the image reads it. Set the health check path to `/healthz`. Set `OPENROUTER_API_KEY` and `PLANNER_ACCESS_TOKEN` in the service's Environment tab, and never in the image.

Measured with Render's free-plan limits (0.1 CPU, 512 MB) simulated on a local machine by `docker run --cpus 0.1 --memory 512m`:
- `/healthz` answers 19.5 s after start.
- The startup warm-up finishes about 55 s after start.
- A 2x2 level then takes 4.7 to 5.7 s end to end.
- Memory peaks at about 120 MB.

On Render's free plan, these also apply:
- After 15 minutes without traffic, the service spins down. Measured on the live service after 21 idle minutes, the first `/healthz` answered in 17.5 s, and the solver was warm 42.6 s later. A level request in that window waits for the warm-up.
- A restart clears stored levels and the in-process rate-limit and budget counters. Use an OpenRouter key with its own low credit limit for the hosted service.

## Full ML stack

The diffusion, LoRA and LLM code needs `pip install -r requirements.txt`. GPU-only extras are in `requirements-gpu.txt`.

## Not working yet

- The asset, character and narrative agents are not started by the coordinator. The character agent uses a removed LangChain API and does not import.
- LoRA training: the trainer has no evaluation against the base model, and it cannot resume after a crash.
- No image-quality number (FID, CLIP score) has been measured. The July 2025 presentation numbers were targets or simulated, not measurements. The simulated files are kept in `archive/simulated-2025/` with an explanation.
- The Unity C# client cannot exchange messages with this bridge yet. It uses the same port and byte order, but its message format differs: `TileManager.cs` sends and expects fields nested under `data` and waits for `chunk_generated`, while the bridge uses top-level fields and sends `chunk_data`; and `MADWEController.cs` sends newline-ended JSON with no length prefix. Its reader also takes the 4-byte length in one read, which can split on a real network. It has not been run in Play mode against this server.
- Chunks match their west and north neighbours only. Borders between different biomes do not match.

## Project structure

```
src/
  agents/          base agent, environment agent, coordinator, other agents
  unity_bridge/    message router (communication.py), TCP bridge (ipc_server.py)
  wfc/             WFC solver (base_wfc.py) and tile rules (hierarchical_wfc.py)
  models/          world state graph (nwsg), diffusion and LoRA code
  planner/         text-to-level: spec, OpenRouter planner, generator and checker, HTTP API
  run_madwe.py     entry point
evals/             planner prompt set and saved eval results
tests/             pytest suite, run in CI on every push
scripts/           data generation, preprocessing, benchmarks, demo scripts
MADWE-Unity/       Unity client (C#)
archive/           withdrawn artifacts, kept for the record
```

## License

Apache License 2.0. See `LICENSE`.
