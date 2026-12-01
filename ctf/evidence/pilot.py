"""Reproducible search calibration for the structured evidence-policy grammar."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from ctf.metrics import wilson, write_csv

from .env import Scenario, evaluate
from .structured import mutate, random_strategy


METHODS = ("random", "sideways_hill")
THRESHOLDS = (100, 250, 500, 1000)


def run_one(method: str, scenario: Scenario, seed: int, calls: int,
            restart_after: int = 30) -> dict:
    if method not in METHODS or calls < 1 or restart_after < 1:
        raise ValueError("invalid search settings")
    rng = random.Random(seed)
    current = None
    current_return = float("-inf")
    failures = 0
    seen = set()
    best_return = float("-inf")
    best_depth = 0
    first_success = None
    start = time.perf_counter()
    for call in range(1, calls + 1):
        restart = current is None or failures >= restart_after
        if method == "random" or restart:
            strategy = random_strategy(rng)
        else:
            strategy = mutate(current, rng)
        result = evaluate(strategy.program(), scenario=scenario)
        best_return = max(best_return, result.reward)
        best_depth = max(best_depth, result.furthest_host)
        if result.success:
            first_success = call
            break
        if method == "sideways_hill":
            previously_seen = strategy.choices in seen
            if restart or result.reward > current_return or (
                    result.reward == current_return and not previously_seen):
                current, current_return, failures = strategy, result.reward, 0
            else:
                failures += 1
            seen.add(strategy.choices)
    return {"method": method, "hosts": scenario.num_hosts,
            "instance_seed": scenario.instance_seed, "reward_mode": scenario.reward_mode,
            "optimizer_seed": seed, "evaluator_call_cap": calls,
            "evaluator_calls": call, "first_success_call": first_success,
            "success": first_success is not None,
            "best_return": best_return, "best_furthest_host": best_depth,
            "wall_seconds": time.perf_counter() - start}


def summarize(rows: list[dict], thresholds: tuple[int, ...]) -> tuple[list[dict], list[dict]]:
    groups = {}
    for row in rows:
        key = (row["method"], row["hosts"], row["instance_seed"], row["reward_mode"])
        groups.setdefault(key, []).append(row)
    summary = []
    curve = []
    for (method, hosts, instance_seed, mode), subset in sorted(groups.items()):
        successes = sum(row["success"] for row in subset)
        low, high = wilson(successes, len(subset))
        common = {"method": method, "hosts": hosts,
                  "instance_seed": instance_seed, "reward_mode": mode,
                  "seeds": len(subset)}
        summary.append({**common, "solved": successes,
                        "fraction": successes / len(subset),
                        "ci95_lower": low, "ci95_upper": high,
                        "median_best_depth": statistics.median(
                            row["best_furthest_host"] for row in subset),
                        "median_evaluator_calls": statistics.median(
                            row["evaluator_calls"] for row in subset),
                        "median_wall_seconds": statistics.median(
                            row["wall_seconds"] for row in subset)})
        for threshold in thresholds:
            solved = sum(row["first_success_call"] is not None and
                         row["first_success_call"] <= threshold for row in subset)
            lower, upper = wilson(solved, len(subset))
            curve.append({**common, "evaluator_calls": threshold, "solved": solved,
                          "fraction": solved / len(subset),
                          "ci95_lower": lower, "ci95_upper": upper})
    return summary, curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hosts", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--instance-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--optimizer-seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--modes", nargs="+", choices=("terminal", "milestones"),
                        default=["terminal", "milestones"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--calls", type=int, default=1000)
    parser.add_argument("--restart-after", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("results/ctf_evidence_pilot"))
    args = parser.parse_args()
    if args.calls < 1 or args.restart_after < 1:
        parser.error("calls and restart-after must be positive")
    settings = {"hosts": args.hosts, "instance_seeds": args.instance_seeds,
                "optimizer_seeds": args.optimizer_seeds, "reward_modes": args.modes,
                "methods": args.methods, "evaluator_call_cap": args.calls,
                "restart_after": args.restart_after,
                "constructor": "structured 13-slot shared evidence policy",
                "success": "evaluator success flag", "confidence_interval": "95% Wilson"}
    args.output.mkdir(parents=True, exist_ok=True)
    settings_path = args.output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("output contains a different pilot configuration")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    rows = []
    for hosts in args.hosts:
        for instance_seed in args.instance_seeds:
            for mode in args.modes:
                scenario = Scenario(hosts, instance_seed, mode)
                for method in args.methods:
                    for seed in args.optimizer_seeds:
                        rows.append(run_one(method, scenario, seed, args.calls,
                                            args.restart_after))
    write_csv(args.output / "per_seed.csv", rows)
    thresholds = tuple(value for value in THRESHOLDS if value <= args.calls)
    if args.calls not in thresholds:
        thresholds += (args.calls,)
    summary, curve = summarize(rows, thresholds)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "success_curve.csv", curve)
    for row in summary:
        print(f"hosts={row['hosts']} mode={row['reward_mode']} "
              f"{row['method']}: {row['solved']}/{row['seeds']} "
              f"median_depth={row['median_best_depth']}")


if __name__ == "__main__":
    main()
