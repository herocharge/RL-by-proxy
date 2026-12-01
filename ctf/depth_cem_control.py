"""Direct-evaluation CEM control using policy-visible chain depth."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import time
from pathlib import Path

from .behavior import behavior_key
from .dsl import Program, segments_for_hosts, sizes_for_segments
from .env import ChainSpec, evaluate
from .metrics import CountingEvaluator, wilson, write_csv
from .search import CEM_BATCH, CEM_ELITE_FRACTION, CEM_SMOOTHING, draw_categorical


ROOT = Path(__file__).resolve().parents[1]


def run_one(hosts, seed, calls, mode="periodic"):
    spec = ChainSpec(hosts, deep_reward_mode=mode)
    sizes = sizes_for_segments(segments_for_hosts(hosts))
    evaluator = CountingEvaluator(calls, lambda program: evaluate(program, spec=spec))
    probabilities = [[1 / size] * size for size in sizes]
    rng = random.Random(seed)
    seen = set()
    proposals = 0
    first_success_call = None
    best_depth = 0
    best_return = float("-inf")
    start = time.perf_counter()
    while evaluator.calls < calls and first_success_call is None:
        batch = []
        batch_limit = min(CEM_BATCH, calls - evaluator.calls)
        while len(batch) < batch_limit:
            program = Program(tuple(draw_categorical(p, rng) for p in probabilities))
            tie_break = rng.random()
            proposals += 1
            key = behavior_key(program.choices)
            if key in seen:
                continue
            seen.add(key)
            result = evaluator(program)
            score = result.furthest_host + 2.0 * result.success + 0.02 * result.reward
            batch.append((score, tie_break, program))
            best_depth = max(best_depth, result.furthest_host)
            best_return = max(best_return, result.reward)
            if result.success:
                first_success_call = evaluator.calls
                break
        if not batch or first_success_call is not None:
            break
        elite_count = max(1, math.ceil(CEM_ELITE_FRACTION * len(batch)))
        elites = sorted(batch, key=lambda item: (-item[0], item[1]))[:elite_count]
        probabilities = [[(1 - CEM_SMOOTHING) *
                          sum(program.choices[slot] == choice for _, _, program in elites) / elite_count
                          + CEM_SMOOTHING / size for choice in range(size)]
                         for slot, size in enumerate(sizes)]
    return {"hosts": hosts, "reward_mode": mode, "method": "depth_cem", "seed": seed,
            "evaluator_call_cap": calls, "evaluator_calls": evaluator.calls,
            "candidate_proposals": proposals, "first_success_call": first_success_call,
            "success": first_success_call is not None, "best_return": best_return,
            "best_furthest_host": best_depth,
            "total_wall_seconds": time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=int, default=2000)
    parser.add_argument("--hosts", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--mode", default="periodic", choices=("late", "periodic", "dense"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/ctf_model_based/depth_cem_control")
    args = parser.parse_args()
    settings = {"calls": args.calls, "hosts": args.hosts, "mode": args.mode,
                "seeds": args.seeds, "method": "depth_cem",
                "score": "furthest_host + 2*success + 0.02*return",
                "behavior_deduplication": True,
                "cem_batch_size": CEM_BATCH, "cem_elite_fraction": CEM_ELITE_FRACTION,
                "cem_uniform_smoothing": CEM_SMOOTHING,
                "wall_time_limit": None}
    args.output.mkdir(parents=True, exist_ok=True)
    settings_path = args.output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("output contains different depth-CEM settings")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    metrics_path = args.output / "per_seed.csv"
    with metrics_path.open(newline="") if metrics_path.exists() else open('/dev/null') as handle:
        rows = list(csv.DictReader(handle)) if metrics_path.exists() else []
    completed = {(int(row["hosts"]), int(row["seed"])) for row in rows}
    for hosts in args.hosts:
        for seed in args.seeds:
            if (hosts, seed) in completed:
                continue
            row = run_one(hosts, seed, args.calls, args.mode)
            rows.append(row)
            write_csv(metrics_path, rows)
            completed.add((hosts, seed))
            print(f"hosts={hosts} seed={seed}: success={row['success']} "
                  f"first={row['first_success_call']} depth={row['best_furthest_host']} "
                  f"calls={row['evaluator_calls']}", flush=True)
    summary = []
    for hosts in args.hosts:
        subset = [row for row in rows if int(row["hosts"]) == hosts]
        solved = [row for row in subset if str(row["success"]) == "True"]
        low, high = wilson(len(solved), len(subset))
        summary.append({"hosts": hosts, "method": "depth_cem", "seeds": len(subset),
                        "solved": len(solved), "fraction": len(solved) / len(subset),
                        "ci95_lower": low, "ci95_upper": high,
                        "median_best_depth": statistics.median(int(row["best_furthest_host"])
                                                               for row in subset),
                        "median_evaluator_calls": statistics.median(int(row["evaluator_calls"])
                                                                    for row in subset),
                        "median_candidate_proposals": statistics.median(int(row["candidate_proposals"])
                                                                       for row in subset),
                        "median_wall_seconds": statistics.median(float(row["total_wall_seconds"])
                                                                  for row in subset)})
    write_csv(args.output / "summary.csv", summary)


if __name__ == "__main__":
    main()
