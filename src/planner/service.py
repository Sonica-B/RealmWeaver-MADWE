"""HTTP API for text-to-level generation.

    POST /levels         {"prompt": "..."}  -> plan, checks and a level id
    GET  /levels/{id}                       -> the same result, without the tiles
    GET  /levels/{id}.png                   -> the level as an image
    GET  /healthz                           -> liveness, model, and budget left today

Guards for a public deploy, all set by environment variables:
    PLANNER_ACCESS_TOKEN        if set, POST /levels needs header X-Access-Token with this value
    PLANNER_RATE_LIMIT_PER_MIN  POST /levels calls per minute across all callers (default 20)
    PLANNER_DAILY_BUDGET_USD    model spend per UTC day before POST /levels returns 503 (default 0.50)

Run: uvicorn planner.service:app --host 0.0.0.0 --port 8000
"""
import hmac
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from planner.llm import MAX_PROMPT_CHARS, Planner, PlannerError
from planner.spec import LevelSpec
from planner.world import build, generate_and_verify, render_png

logger = logging.getLogger(__name__)

MAX_STORED_LEVELS = 200  # ponytail: in-memory store, lost on restart; use Redis or a DB to share across instances
UNKNOWN_COST_USD = 0.001  # counted when the provider reports no cost; above every measured request


class LevelRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    seed: Optional[int] = Field(default=None, ge=0, le=2**31 - 1)


def create_app(planner: Optional[Planner] = None, access_token: Optional[str] = None,
               rate_limit_per_min: Optional[int] = None, daily_budget_usd: Optional[float] = None) -> FastAPI:
    warm = {"done": False}

    def warm_up():
        """Run one tiny level so the first real request does not pay the solver's start-up
        cost. At 0.1 CPU (Render's free plan) that cost was about 28 s."""
        start = time.perf_counter()
        try:
            build(LevelSpec(width_regions=1, height_regions=1, biomes=["forest"], dominant_biome=None,
                            lakes="few", paths=True), seed=0)
            warm["done"] = True
            logger.info("solver warm after %.1f s", time.perf_counter() - start)
        except Exception:
            logger.exception("solver warm-up failed; the first request will be slow")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # A background thread, so /healthz answers at once while the solver warms
        threading.Thread(target=warm_up, daemon=True, name="solver-warm-up").start()
        yield

    app = FastAPI(title="RealmWeaver text-to-level", lifespan=lifespan)
    planner = planner or Planner()
    token = access_token if access_token is not None else os.environ.get("PLANNER_ACCESS_TOKEN", "")
    rate_limit = rate_limit_per_min if rate_limit_per_min is not None else int(
        os.environ.get("PLANNER_RATE_LIMIT_PER_MIN", 20))
    budget = daily_budget_usd if daily_budget_usd is not None else float(
        os.environ.get("PLANNER_DAILY_BUDGET_USD", 0.50))
    levels: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    lock = threading.Lock()  # FastAPI runs sync handlers on a thread pool
    recent_calls: deque = deque()  # ponytail: one global window per process, per-client limits need a shared store
    spend: Dict[str, Any] = {"day": "", "usd": 0.0}  # model spend for one UTC day

    def spent_today() -> float:
        today = datetime.now(timezone.utc).date().isoformat()
        if spend["day"] != today:
            spend["day"], spend["usd"] = today, 0.0
        return spend["usd"]

    def admit(given_token: Optional[str]):
        """Refuse the request before it spends money: wrong token, too many calls, or budget used"""
        if token and not hmac.compare_digest(given_token or "", token):
            raise HTTPException(status_code=401, detail="missing or wrong X-Access-Token")
        if not planner.api_key:
            raise HTTPException(status_code=503, detail="no model key configured (OPENROUTER_API_KEY)")
        with lock:
            if spent_today() >= budget:
                raise HTTPException(status_code=503, detail="daily model budget reached, try again tomorrow (UTC)")
            now = time.monotonic()
            while recent_calls and now - recent_calls[0] > 60:
                recent_calls.popleft()
            if len(recent_calls) >= rate_limit:
                raise HTTPException(status_code=429, detail=f"rate limit of {rate_limit} requests per minute",
                                    headers={"Retry-After": "60"})
            recent_calls.append(now)

    @app.get("/healthz")
    def healthz():
        with lock:
            left = round(max(0.0, budget - spent_today()), 6)
        return {"status": "ok", "model": planner.model, "model_key_set": bool(planner.api_key),
                "access_token_required": bool(token), "budget_left_today_usd": left,
                "solver_warm": warm["done"]}

    @app.post("/levels")
    def create_level(body: LevelRequest, x_access_token: Optional[str] = Header(default=None)):
        admit(x_access_token)
        start = time.perf_counter()
        try:
            plan = planner.plan(body.prompt)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except PlannerError as e:
            logger.warning("Planning failed: %s", e)
            with lock:  # a failed call may still have been billed
                spent_today()
                spend["usd"] += UNKNOWN_COST_USD
            raise HTTPException(status_code=502, detail=f"planning failed: {e}")
        with lock:
            spent_today()
            spend["usd"] += plan.cost_usd if plan.cost_usd is not None else UNKNOWN_COST_USD
        level = generate_and_verify(plan.spec, seed=body.seed)
        level_id = uuid.uuid4().hex[:12]
        result = {
            "id": level_id,
            "prompt": body.prompt,
            "spec": plan.spec.model_dump(),
            "satisfied": level["satisfied"],
            "checks": level["checks"],
            "attempts": level["attempts"],
            "seed": level["seed"],
            "plan": {"model": plan.model, "latency_s": plan.latency_s, "repairs": plan.repairs,
                     "input_tokens": plan.input_tokens, "output_tokens": plan.output_tokens,
                     "reasoning_tokens": plan.reasoning_tokens,
                     "cost_usd": plan.cost_usd},
            "generation_s": level["generation_s"],
            "total_s": round(time.perf_counter() - start, 3),
            "image": f"/levels/{level_id}.png",
        }
        with lock:
            levels[level_id] = {**result, "grid": level["grid"]}
            while len(levels) > MAX_STORED_LEVELS:
                levels.popitem(last=False)
        logger.info("level %s: satisfied=%s attempts=%d model=%s cost=%s total_s=%.3f",
                    level_id, result["satisfied"], result["attempts"], plan.model, plan.cost_usd, result["total_s"])
        return result

    def stored(level_id: str) -> Dict[str, Any]:
        with lock:
            level = levels.get(level_id)
        if level is None:
            raise HTTPException(status_code=404, detail="unknown level id")
        return level

    @app.get("/levels/{level_id}.png")
    def level_png(level_id: str):
        return Response(content=render_png(stored(level_id)["grid"]), media_type="image/png")

    @app.get("/levels/{level_id}")
    def get_level(level_id: str):
        return {k: v for k, v in stored(level_id).items() if k != "grid"}

    return app


# This module is the service entry point: uvicorn configures only its own loggers,
# so set up the root logger here for the planner's log lines
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
app = create_app()
