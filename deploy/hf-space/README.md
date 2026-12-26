---
title: RealmWeaver Text-to-Level
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
license: apache-2.0
short_description: An LLM planner turns a level request into a WFC tile world
---

# RealmWeaver text-to-level

Type a level request in plain language. An LLM planner turns it into a validated level spec. Wave Function Collapse builds the tile world, and a checker measures whether the world meets every constraint in the spec.

Source: the `src/planner` and `src/wfc` packages of [RealmWeaver-MADWE](https://github.com/Sonica-B/RealmWeaver-MADWE).

## Use it

`POST /levels` needs an access token in the `X-Access-Token` header. Ask the owner for one.

```bash
curl -X POST https://<space-url>/levels \
  -H "Content-Type: application/json" -H "X-Access-Token: <token>" \
  -d '{"prompt": "mostly forest with a few lakes, 3 by 2"}'
```

The reply holds:
- the spec;
- every check with its measured value;
- the number of attempts;
- the model, latency, tokens and cost of the plan;
- an image path, `/levels/<id>.png`.

`GET /healthz` shows the model, whether a token is required, and the budget left today. `GET /docs` shows the API schema.

## Limits

- 20 requests per minute across all callers, and a daily model budget. A request past either limit gets 429 or 503.
- Levels are kept in memory, at most 200, and are lost when the Space restarts or sleeps.
- The planner model reads "dry" as having lakes on some prompts. The eval results are in the source repo under `evals/results/`.
