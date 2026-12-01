"""Model-based program search with a fixed real-call and thinking-time budget."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import statistics
import time
from pathlib import Path

from .behavior import behavior_key
from .dsl import random_program, segments_for_hosts, sizes_for_segments
from .env import ChainSpec, evaluate
from .metrics import CountingEvaluator, wilson, write_csv
from .model_planners import plan
from .search import CEM_BATCH, CEM_ELITE_FRACTION, CEM_SMOOTHING
from .world_model import TraceWorldModel


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("model_cem", "beam", "uct")
MODES = ("late", "periodic", "dense")
THRESHOLDS = (100, 250, 500, 1000, 2000)


def run_one(hosts, mode, method, seed, calls, think_seconds, bootstrap=32, batch_size=32):
    if method not in METHODS:
        raise ValueError(method)
    spec = ChainSpec(hosts, deep_reward_mode=mode)
    sizes = sizes_for_segments(segments_for_hosts(hosts))
    rng = random.Random(seed)
    model = TraceWorldModel(hosts, spec.max_steps)
    evaluator = CountingEvaluator(calls, lambda program, **kw: evaluate(program, spec=spec, **kw))
    probabilities = [[1 / size] * size for size in sizes] if method == "model_cem" else None
    seen_behaviors = set()
    think_used = 0.0
    evaluator_seconds = 0.0
    proposals = 0
    best_return = float("-inf")
    best_depth = 0
    first_success_call = None
    events = []
    start = time.perf_counter()

    def fresh_random():
        nonlocal proposals
        while True:
            program = random_program(rng, segments_for_hosts(hosts))
            proposals += 1
            if behavior_key(program.choices) not in seen_behaviors:
                return program

    while evaluator.calls < calls and first_success_call is None:
        remaining_calls = calls - evaluator.calls
        current_batch = min(batch_size, remaining_calls)
        candidates = []
        if evaluator.calls >= bootstrap and think_used < think_seconds:
            remaining_batches = (remaining_calls + batch_size - 1) // batch_size
            allocation = max(0.0, (think_seconds - think_used) / remaining_batches)
            planning_start = time.perf_counter()
            candidates, considered = plan(method, model, sizes, rng, allocation,
                                          seen_behaviors, current_batch, probabilities)
            think_used += time.perf_counter() - planning_start
            proposals += considered
        selected = set()
        for program in candidates:
            key = behavior_key(program.choices)
            if key not in seen_behaviors and key not in selected:
                selected.add(key)
            if len(selected) >= current_batch:
                break
        # Include every planned candidate before filling the rest at random.
        batch = []
        for program in candidates:
            key = behavior_key(program.choices)
            if key in selected:
                batch.append(program)
                selected.remove(key)
        filling_start = time.perf_counter()
        planned_keys = {behavior_key(program.choices) for program in batch}
        while len(batch) < current_batch:
            program = fresh_random()
            key = behavior_key(program.choices)
            if key not in planned_keys:
                planned_keys.add(key)
                batch.append(program)
        think_used += time.perf_counter() - filling_start
        for program in batch:
            key = behavior_key(program.choices)
            if key in seen_behaviors:
                continue
            seen_behaviors.add(key)
            evaluation_start = time.perf_counter()
            result = evaluator(program, trace=True)
            evaluator_seconds += time.perf_counter() - evaluation_start
            new_depth = result.furthest_host > best_depth
            best_depth = max(best_depth, result.furthest_host)
            best_return = max(best_return, result.reward)
            if result.success and first_success_call is None:
                first_success_call = evaluator.calls
            training_start = time.perf_counter()
            if think_used < think_seconds:
                model.add_result(result)
            think_used += time.perf_counter() - training_start
            if new_depth or result.success or evaluator.calls in THRESHOLDS:
                events.append({"evaluator_calls": evaluator.calls,
                               "thinking_seconds": think_used,
                               "total_wall_seconds": time.perf_counter() - start,
                               "best_furthest_host": best_depth,
                               "best_return": best_return,
                               "success": result.success,
                               "model_episodes": model.episodes,
                               "model_queries": model.queries})
            if first_success_call is not None:
                break
    row = {"hosts": hosts, "reward_mode": mode, "method": method, "seed": seed,
           "evaluator_call_cap": calls, "thinking_time_pool_seconds": think_seconds,
           "evaluator_calls": evaluator.calls, "first_success_call": first_success_call,
           "success": first_success_call is not None, "best_return": best_return,
           "best_furthest_host": best_depth, "candidate_proposals": proposals,
           "model_queries": model.queries, "model_episodes": model.episodes,
           "thinking_seconds": think_used, "evaluator_seconds": evaluator_seconds,
           "total_wall_seconds": time.perf_counter() - start}
    return row, events


def summarize(rows, hosts, modes, methods, think_values, thresholds):
    summary, curve = [], []
    for hosts_count in hosts:
        for mode in modes:
            for method in methods:
                for think_value in think_values:
                    subset = [row for row in rows if int(row["hosts"]) == hosts_count
                              and row["reward_mode"] == mode and row["method"] == method
                              and float(row["thinking_time_pool_seconds"]) == think_value]
                    if not subset:
                        continue
                    solved = [row for row in subset if str(row["success"]) == "True"]
                    low, high = wilson(len(solved), len(subset))
                    summary.append({
                        "hosts": hosts_count, "reward_mode": mode, "method": method,
                        "thinking_time_pool_seconds": think_value, "seeds": len(subset),
                        "solved": len(solved), "fraction": len(solved) / len(subset),
                        "ci95_lower": low, "ci95_upper": high,
                        "median_evaluator_calls": statistics.median(int(r["evaluator_calls"]) for r in subset),
                        "median_best_depth": statistics.median(int(r["best_furthest_host"]) for r in subset),
                        "median_model_queries": statistics.median(int(r["model_queries"]) for r in subset),
                        "median_thinking_seconds": statistics.median(float(r["thinking_seconds"]) for r in subset),
                        "median_total_wall_seconds": statistics.median(float(r["total_wall_seconds"]) for r in subset),
                    })
                    for threshold in thresholds:
                        successes = sum(row["first_success_call"] not in (None, "")
                                        and int(row["first_success_call"]) <= threshold
                                        for row in subset)
                        ci_low, ci_high = wilson(successes, len(subset))
                        curve.append({
                            "hosts": hosts_count, "reward_mode": mode, "method": method,
                            "thinking_time_pool_seconds": think_value,
                            "evaluator_calls": threshold, "seeds": len(subset),
                            "solved": successes, "fraction": successes / len(subset),
                            "ci95_lower": ci_low, "ci95_upper": ci_high,
                        })
    return summary, curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=int, default=2000)
    parser.add_argument("--thinking-seconds", type=float, nargs="+", default=[10.0])
    parser.add_argument("--hosts", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["periodic"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--bootstrap", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=ROOT / "results/ctf_model_based")
    args = parser.parse_args()
    if args.calls < 1 or any(value <= 0 for value in args.thinking_seconds):
        parser.error("call and thinking budgets must be positive")
    if args.bootstrap < 1 or args.batch_size < 1:
        parser.error("bootstrap and batch size must be positive")
    if any(len(set(values)) != len(values) for values in
           (args.hosts, args.modes, args.seeds, args.methods, args.thinking_seconds)):
        parser.error("settings lists must contain unique values")
    thresholds = [value for value in THRESHOLDS if value <= args.calls]
    if args.calls not in thresholds:
        thresholds.append(args.calls)
    settings = {"evaluator_call_cap": args.calls,
                "thinking_time_pool_seconds": args.thinking_seconds,
                "hosts": args.hosts, "reward_modes": args.modes,
                "seeds": args.seeds, "methods": args.methods,
                "bootstrap_evaluations": args.bootstrap,
                "real_batch_size": args.batch_size,
                "thresholds": thresholds,
                "surrogate": "empirical observable one-step trace model with history/role backoff",
                "surrogate_inputs": "host passed to policy; four observation bits; chosen action; previous observation/action; reward; termination",
                "surrogate_excludes": "access arrays, credentials, transition source, validation reference, census",
                "planning_time": "per-seed pool counts model updates, model rollouts, and candidate generation; excludes actual evaluator time",
                "model_cem_batch_size": CEM_BATCH,
                "model_cem_elite_fraction": CEM_ELITE_FRACTION,
                "model_cem_uniform_smoothing": CEM_SMOOTHING,
                "confidence_interval": "two-sided 95% Wilson score",
                "python": platform.python_version()}
    args.output.mkdir(parents=True, exist_ok=True)
    settings_path = args.output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("output contains a different model-based study configuration")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    metrics_path = args.output / "per_seed.csv"
    with metrics_path.open(newline="") if metrics_path.exists() else open('/dev/null') as handle:
        rows = list(csv.DictReader(handle)) if metrics_path.exists() else []
    completed = {(int(row["hosts"]), row["reward_mode"], row["method"], int(row["seed"]),
                  float(row["thinking_time_pool_seconds"])) for row in rows}
    for hosts in args.hosts:
        for mode in args.modes:
            for method in args.methods:
                for think_seconds in args.thinking_seconds:
                    for seed in args.seeds:
                        key = (hosts, mode, method, seed, think_seconds)
                        if key in completed:
                            continue
                        row, events = run_one(hosts, mode, method, seed, args.calls,
                                              think_seconds, args.bootstrap, args.batch_size)
                        rows.append(row)
                        write_csv(metrics_path, rows)
                        if events:
                            write_csv(args.output / "events" /
                                      f"h{hosts}_{mode}_{method}_t{think_seconds:g}_s{seed}.csv", events)
                        completed.add(key)
                        print(f"hosts={hosts} mode={mode} {method} think={think_seconds:g}s "
                              f"seed={seed}: success={row['success']} "
                              f"first={row['first_success_call']} depth={row['best_furthest_host']} "
                              f"calls={row['evaluator_calls']} model_queries={row['model_queries']} "
                              f"wall={row['total_wall_seconds']:.2f}s", flush=True)
    summary, curve = summarize(rows, args.hosts, args.modes, args.methods,
                               args.thinking_seconds, thresholds)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "success_curve.csv", curve)


if __name__ == "__main__":
    main()
