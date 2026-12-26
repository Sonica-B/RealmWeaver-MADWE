"""Evaluate planner models on the fixed prompt set in evals/planner_prompts.jsonl.

For each model and prompt it records:
- valid: the model returned a spec that passes validation (repairs allowed)
- field accuracy: share of gold fields the spec matches (biomes compared as sets)
- satisfied: the generated level passes every check in planner/world.py
- latency, tokens and the cost OpenRouter reports

    set OPENROUTER_API_KEY=...
    python scripts/eval_planner.py --models z-ai/glm-5.3:free,deepseek/deepseek-v4.1-flash-1214
    python scripts/eval_planner.py --prompts evals/planner_prompts_hard.jsonl --models ...

Results go to evals/results/<UTC timestamp>.json with every raw reply, so any
number in a README can be traced to a file.
"""
import argparse
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from planner.llm import Planner, PlannerError
from planner.world import generate_and_verify

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "evals" / "planner_prompts.jsonl"
RESULTS = ROOT / "evals" / "results"


def field_mismatches(spec: dict, gold: dict) -> list:
    """Gold fields the spec gets wrong. Biomes compare as sets."""
    wrong = []
    for key, want in gold.items():
        got = spec.get(key)
        same = set(got or []) == set(want) if key == "biomes" else got == want
        if not same:
            wrong.append(key)
    return wrong


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))] if values else None


def run_model(model: str, prompts: list, seed: int, pause_s: float) -> dict:
    planner = Planner(model=model)
    rows = []
    for item in prompts:
        row = {"id": item["id"], "prompt": item["prompt"]}
        try:
            plan = planner.plan(item["prompt"])
            spec = plan.spec.model_dump()
            level = generate_and_verify(plan.spec, seed=seed)
            wrong = field_mismatches(spec, item["gold"])
            row.update(valid=True, spec=spec, raw=plan.raw, repairs=plan.repairs,
                       field_matches=len(item["gold"]) - len(wrong), field_total=len(item["gold"]),
                       wrong_fields=wrong,
                       satisfied=level["satisfied"], attempts=level["attempts"],
                       failed_checks=[c["constraint"] for c in level["checks"] if not c["passed"]],
                       latency_s=plan.latency_s, input_tokens=plan.input_tokens,
                       output_tokens=plan.output_tokens, reasoning_tokens=plan.reasoning_tokens,
                       cost_usd=plan.cost_usd)
        except PlannerError as e:
            row.update(valid=False, error=str(e))
        rows.append(row)
        print(f"  {model} {item['id']}: " + ("valid" if row["valid"] else f"INVALID ({row['error'][:80]})"),
              flush=True)
        time.sleep(pause_s)  # stay under free-tier rate limits

    valid = [r for r in rows if r["valid"]]
    scored = [r for r in valid if r["field_total"]]
    costs = [r["cost_usd"] for r in valid if r["cost_usd"] is not None]
    latencies = [r["latency_s"] for r in valid]
    summary = {
        "model": model,
        "prompts": len(rows),
        "valid": len(valid),
        "repairs": sum(r["repairs"] for r in valid),
        "field_accuracy": (round(sum(r["field_matches"] for r in scored) / sum(r["field_total"] for r in scored), 3)
                           if scored else None),
        "wrong_fields": dict(sorted(Counter(k for r in valid for k in r["wrong_fields"]).items())),
        "prompts_with_errors": [r["id"] for r in valid if r["wrong_fields"]],
        "satisfied": sum(r["satisfied"] for r in valid),
        "latency_p50_s": percentile(latencies, 0.5),
        "latency_p95_s": percentile(latencies, 0.95),
        "cost_total_usd": round(sum(costs), 6) if costs else None,
        "cost_per_request_usd": round(statistics.mean(costs), 7) if costs else None,
    }
    return {"summary": summary, "rows": rows}


def aggregate(runs: list) -> dict:
    """Pool repeat runs of one model: accuracy spread, pooled latency and cost,
    and how many runs each prompt was wrong or invalid in"""
    rows = [row for run in runs for row in run["rows"]]
    valid = [row for row in rows if row["valid"]]
    accs = [run["summary"]["field_accuracy"] for run in runs if run["summary"]["field_accuracy"] is not None]
    costs = [row["cost_usd"] for row in valid if row["cost_usd"] is not None]
    latencies = [row["latency_s"] for row in valid]
    errors = Counter(row["id"] for row in rows if not row["valid"] or row["wrong_fields"])
    return {
        "model": runs[0]["summary"]["model"],
        "runs": len(runs),
        "prompts": len(rows),
        "valid": len(valid),
        "satisfied": sum(row["satisfied"] for row in valid),
        "field_accuracy": {"mean": round(statistics.mean(accs), 3) if accs else None,
                           "min": min(accs) if accs else None, "max": max(accs) if accs else None},
        "latency_p50_s": percentile(latencies, 0.5),
        "latency_p95_s": percentile(latencies, 0.95),
        "cost_per_request_usd": round(statistics.mean(costs), 7) if costs else None,
        "cost_total_usd": round(sum(costs), 6) if costs else None,
        "error_prompts": dict(sorted(errors.items())),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", required=True, help="comma-separated OpenRouter model ids")
    parser.add_argument("--prompts", type=Path, default=PROMPTS, help="JSONL prompt set")
    parser.add_argument("--seed", type=int, default=0, help="world seed, fixed so runs compare")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds between calls (free tiers)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N prompts")
    parser.add_argument("--repeats", type=int, default=1, help="runs per model, to measure run-to-run noise")
    args = parser.parse_args(argv)

    text = args.prompts.read_text(encoding="utf-8")
    prompts = [json.loads(line) for line in text.splitlines() if line.strip()]
    prompts = prompts[:args.limit] if args.limit else prompts
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    results = []
    for model in models:
        for repeat in range(1, args.repeats + 1):
            print(f"{model}, run {repeat} of {args.repeats}", flush=True)
            result = run_model(model, prompts, args.seed, args.pause)
            result["summary"]["repeat"] = repeat
            results.append(result)
    aggregates = [aggregate([r for r in results if r["summary"]["model"] == m]) for m in models]

    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = RESULTS / f"{stamp}.json"
    out.write_text(json.dumps({"run_at_utc": stamp, "seed": args.seed, "prompt_file": args.prompts.name,
                               "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                               "prompt_count": len(prompts), "repeats": args.repeats,
                               "aggregates": aggregates, "results": results}, indent=2), encoding="utf-8")

    print(f"\n{'model':45s} valid  field_acc  satisfied  p50_s  p95_s  cost/request")
    for r in results:
        s = r["summary"]
        print(f"{s['model']:45s} {s['valid']:>2}/{s['prompts']:<3} {str(s['field_accuracy']):>9}  "
              f"{s['satisfied']:>4}/{s['valid']:<4} {str(s['latency_p50_s']):>6} {str(s['latency_p95_s']):>6}  "
              f"{s['cost_per_request_usd']}")
        if s["wrong_fields"]:
            print(f"{'':45s} wrong fields {s['wrong_fields']} in {s['prompts_with_errors']}")
    if args.repeats > 1:
        print(f"\n{'model':45s} runs  valid    field_acc mean (min-max)   p50_s  p95_s  cost/request  error prompts (runs)")
        for a in aggregates:
            acc = a["field_accuracy"]
            print(f"{a['model']:45s} {a['runs']:>4}  {a['valid']:>3}/{a['prompts']:<4} "
                  f"{acc['mean']} ({acc['min']}-{acc['max']})".ljust(84) +
                  f"{a['latency_p50_s']:>6} {a['latency_p95_s']:>6}  {a['cost_per_request_usd']}  {a['error_prompts']}")
    print(f"\nResults: {out}")
    return 0 if all(r["summary"]["valid"] == r["summary"]["prompts"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
