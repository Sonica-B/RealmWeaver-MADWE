"""Text-to-level planner: spec rules, generator and checker, OpenRouter client, API.
The OpenRouter tests use httpx.MockTransport, so they need no key and no network."""
import json
import time

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from planner.llm import MAX_PROMPT_CHARS, Planner, PlannerError
from planner.service import create_app
from planner.spec import LevelSpec, llm_json_schema
from planner.world import LAKE_TILES, PATH, build, check, generate_and_verify

GOOD = {"width_regions": 2, "height_regions": 1, "biomes": ["forest", "desert"],
        "dominant_biome": "forest", "lakes": "few", "paths": True}


def spec(**overrides):
    return LevelSpec(**{**GOOD, **overrides})


# --- spec rules -------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    {"dominant_biome": "cyberpunk"},                       # dominant not allowed
    {"biomes": ["desert"], "lakes": "few"},                # lakes without forest
    {"biomes": ["desert"], "lakes": "none", "paths": True},  # paths without forest
    {"biomes": ["forest", "forest"]},                      # repeated biome
    {"width_regions": 5},                                  # out of range
    {"biomes": ["lava"]},                                  # unknown biome
])
def test_invalid_specs_are_rejected(bad):
    with pytest.raises(ValidationError):
        spec(**bad)


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        LevelSpec(**GOOD, colour="red")


def test_llm_schema_is_strict():
    schema = llm_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])


# --- generator and checker --------------------------------------------------

def test_constraints_that_hold_by_construction():
    s = spec(biomes=["forest"], dominant_biome=None, lakes="none", paths=False, width_regions=1)
    level = build(s, seed=3)
    assert level["grid"].shape == (128, 128)
    assert not np.isin(level["grid"], LAKE_TILES).any()
    assert not (level["grid"] == PATH).any()


def test_only_allowed_biomes_appear():
    s = spec(biomes=["desert", "cyberpunk"], dominant_biome=None, lakes="none", paths=False,
             width_regions=4, height_regions=4)
    level = build(s, seed=1)
    assert {int(r) for r in np.unique(level["region_map"])} <= {102, 103}


@pytest.mark.parametrize("overrides", [
    {},
    {"lakes": "many", "paths": False},
    {"biomes": ["forest"], "dominant_biome": None, "lakes": "none"},
    {"biomes": ["cyberpunk"], "dominant_biome": None, "lakes": "none", "paths": False},
])
def test_generated_levels_meet_their_spec(overrides):
    result = generate_and_verify(spec(**overrides), seed=0)
    assert result["satisfied"], result["checks"]


def test_checker_catches_a_violation():
    s = spec(biomes=["forest"], dominant_biome=None, lakes="none", paths=False)
    level = build(s, seed=0)
    level["grid"][0, 0] = PATH  # break the "no paths" constraint by hand
    failed = {c["constraint"] for c in check(s, level) if not c["passed"]}
    assert failed == {"paths"}


# --- OpenRouter client ------------------------------------------------------

def reply(content, cost=0.0001, status=200, headers=None):
    body = {"choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 60, "cost": cost}}
    return httpx.Response(status, json=body, headers=headers)


def planner_with(responses, **kwargs):
    """A Planner whose HTTP calls return the given responses in order"""
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return Planner(api_key="test-key", model="test/model", client=client, backoff_s=0, **kwargs), sent


def test_valid_reply_becomes_a_plan():
    planner, sent = planner_with([reply(json.dumps(GOOD))])
    plan = planner.plan("a forest")
    assert plan.spec == LevelSpec(**GOOD)
    assert (plan.input_tokens, plan.output_tokens, plan.cost_usd, plan.repairs) == (900, 60, 0.0001, 0)
    body = sent[0]
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["max_tokens"] <= 1500 and body["reasoning"] == {"effort": "low"}
    assert "a forest" not in body["messages"][0]["content"]  # user text never in the system prompt
    assert body["messages"][1]["content"] == "<request>\na forest\n</request>"


def test_invalid_reply_gets_one_repair():
    planner, sent = planner_with([reply('{"width_regions": 9}'), reply(json.dumps(GOOD))])
    plan = planner.plan("a forest")
    assert plan.repairs == 1 and plan.calls == 2
    assert "invalid" in sent[1]["messages"][-1]["content"]


def test_two_invalid_replies_fail():
    planner, _ = planner_with([reply("not json"), reply("still not json")])
    with pytest.raises(PlannerError):
        planner.plan("a forest")


def test_rate_limit_is_retried():
    planner, sent = planner_with([httpx.Response(429, headers={"retry-after": "0"}), reply(json.dumps(GOOD))])
    assert planner.plan("a forest").spec.biomes == ["forest", "desert"]
    assert len(sent) == 2


def test_persistent_server_error_fails_after_retries():
    planner, sent = planner_with([httpx.Response(503) for _ in range(4)], max_retries=3)
    with pytest.raises(PlannerError):
        planner.plan("a forest")
    assert len(sent) == 4


def test_dropped_connection_is_retried():
    # Before the fix only timeouts were retried; a reset connection gave the caller a 500
    planner, sent = planner_with([httpx.RemoteProtocolError("Server disconnected"), reply(json.dumps(GOOD))])
    assert planner.plan("a forest").spec.biomes == GOOD["biomes"]
    assert len(sent) == 2


@pytest.mark.parametrize("bad", [
    httpx.Response(200, text="<html>gateway error</html>"),
    httpx.Response(200, json={"choices": []}),
    httpx.Response(200, json=["not", "an", "object"]),
])
def test_malformed_reply_is_a_planner_error(bad):
    # A JSONDecodeError is a ValueError, which the service reports as the user's 422
    planner, _ = planner_with([bad])
    with pytest.raises(PlannerError, match="malformed reply"):
        planner.plan("a forest")


def test_refusal_fails():
    planner, _ = planner_with([httpx.Response(200, json={"choices": [{"message": {"content": None, "refusal": "no"}}]})])
    with pytest.raises(PlannerError, match="refused"):
        planner.plan("a forest")


def test_reasoning_that_uses_the_whole_budget_is_reported_as_such():
    # Before the fix this was reported as a refusal
    empty = {"choices": [{"message": {"content": ""}, "finish_reason": "length"}],
             "usage": {"completion_tokens": 1500, "completion_tokens_details": {"reasoning_tokens": 1500}}}
    planner, _ = planner_with([httpx.Response(200, json=empty)])
    with pytest.raises(PlannerError, match="ran out of tokens; 1500 reasoning tokens"):
        planner.plan("a forest")


def test_missing_key_and_bad_prompts():
    with pytest.raises(PlannerError):
        Planner(api_key="", model="m").plan("a forest")
    planner, _ = planner_with([])
    with pytest.raises(ValueError):
        planner.plan("x" * (MAX_PROMPT_CHARS + 1))
    with pytest.raises(ValueError):
        planner.plan("   ")


# --- HTTP API ---------------------------------------------------------------

def test_api_end_to_end():
    planner, _ = planner_with([reply(json.dumps({**GOOD, "biomes": ["forest"], "dominant_biome": None}))])
    client = TestClient(create_app(planner))
    assert client.get("/healthz").json()["model_key_set"] is True
    r = client.post("/levels", json={"prompt": "a forest", "seed": 0})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["satisfied"] and body["plan"]["cost_usd"] == 0.0001
    assert client.get(f"/levels/{body['id']}").json()["spec"] == body["spec"]
    png = client.get(body["image"])
    assert png.headers["content-type"] == "image/png" and png.content[:4] == b"\x89PNG"
    assert client.get("/levels/nope").status_code == 404


def forest_reply():
    return reply(json.dumps({**GOOD, "biomes": ["forest"], "dominant_biome": None}))


def test_access_token_is_required_when_set():
    planner, _ = planner_with([forest_reply()])
    client = TestClient(create_app(planner, access_token="s3cret"))
    assert client.post("/levels", json={"prompt": "a forest"}).status_code == 401
    assert client.post("/levels", json={"prompt": "a forest"}, headers={"X-Access-Token": "nope"}).status_code == 401
    ok = client.post("/levels", json={"prompt": "a forest"}, headers={"X-Access-Token": "s3cret"})
    assert ok.status_code == 200


def test_rate_limit_refuses_before_calling_the_model():
    planner, sent = planner_with([forest_reply(), forest_reply()])
    client = TestClient(create_app(planner, rate_limit_per_min=2))
    codes = [client.post("/levels", json={"prompt": "a forest"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert len(sent) == 2  # the refused request never reached OpenRouter


def test_daily_budget_stops_spending():
    planner, sent = planner_with([forest_reply()])  # reply() reports $0.0001 per call
    client = TestClient(create_app(planner, daily_budget_usd=0.0001))
    assert client.post("/levels", json={"prompt": "a forest"}).status_code == 200
    assert client.get("/healthz").json()["budget_left_today_usd"] == 0.0
    assert client.post("/levels", json={"prompt": "a forest"}).status_code == 503
    assert len(sent) == 1


def test_startup_warms_the_solver():
    planner, _ = planner_with([])
    with TestClient(create_app(planner)) as client:  # "with" runs the startup hook
        deadline = time.time() + 60
        while not client.get("/healthz").json()["solver_warm"]:
            assert time.time() < deadline, "solver did not warm within 60 s"
            time.sleep(0.05)


def test_api_errors():
    no_key = TestClient(create_app(Planner(api_key="", model="m")))
    assert no_key.post("/levels", json={"prompt": "a forest"}).status_code == 503
    planner, _ = planner_with([reply("bad"), reply("bad")])
    client = TestClient(create_app(planner))
    assert client.post("/levels", json={"prompt": ""}).status_code == 422
    assert client.post("/levels", json={"prompt": "a forest"}).status_code == 502
    planner, _ = planner_with([httpx.Response(200, text="not json")])
    assert TestClient(create_app(planner)).post("/levels", json={"prompt": "a forest"}).status_code == 502


def test_same_seed_gives_the_same_level_under_concurrency():
    # build() reseeds the global generators; without the lock, overlapping builds mixed them
    from concurrent.futures import ThreadPoolExecutor
    level_spec = spec(width_regions=1, height_regions=1)
    expected = build(level_spec, seed=7)["grid"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        grids = list(pool.map(lambda s: build(level_spec, seed=s)["grid"], [7, 8, 7, 9, 7, 10]))
    for grid in grids[0::2]:
        assert np.array_equal(grid, expected)
