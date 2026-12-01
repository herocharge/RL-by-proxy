"""Evaluator-call calibration of structured random and sideways hill search."""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

from ctf.metrics import wilson

from .env import Scenario, evaluate
from .structured import STRATEGY_SIZES, mutate, random_strategy


METHODS = ("random", "sideways_hill")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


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
    best_level = 0
    best_artifacts = 0
    first_success = None
    start = time.perf_counter()
    for call in range(1, calls + 1):
        restart = current is None or failures >= restart_after
        strategy = random_strategy(rng) if method == "random" or restart else mutate(current, rng)
        result = evaluate(strategy.program(), scenario=scenario)
        best_return = max(best_return, result.reward)
        best_level = max(best_level, result.furthest_level)
        best_artifacts = max(best_artifacts, result.artifacts_collected)
        if result.success:
            first_success = call
            break
        if method == "sideways_hill":
            previously_seen = strategy.choices in seen
            if (restart or result.reward > current_return or
                    (result.reward == current_return and not previously_seen)):
                current, current_return, failures = strategy, result.reward, 0
            else:
                failures += 1
            seen.add(strategy.choices)
    return {"method": method, "levels": scenario.levels, "hosts": scenario.num_hosts,
            "instance_seed": scenario.instance_seed, "reward_mode": scenario.reward_mode,
            "optimizer_seed": seed, "evaluator_call_cap": calls,
            "evaluator_calls": call, "first_success_call": first_success,
            "success": first_success is not None, "best_return": best_return,
            "best_furthest_level": best_level, "best_artifacts": best_artifacts,
            "wall_seconds": time.perf_counter() - start}


def summarize(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        key = (row["method"], row["levels"], row["instance_seed"], row["reward_mode"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (method, levels, instance_seed, mode), subset in sorted(groups.items()):
        solved = sum(row["success"] for row in subset)
        low, high = wilson(solved, len(subset))
        summary.append({"method": method, "levels": levels, "hosts": 3 * levels + 1,
                        "instance_seed": instance_seed, "reward_mode": mode,
                        "seeds": len(subset), "solved": solved,
                        "fraction": solved / len(subset),
                        "ci95_lower": low, "ci95_upper": high,
                        "median_best_level": statistics.median(
                            row["best_furthest_level"] for row in subset),
                        "median_best_artifacts": statistics.median(
                            row["best_artifacts"] for row in subset),
                        "median_wall_seconds": statistics.median(
                            row["wall_seconds"] for row in subset)})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--instance-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--optimizer-seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--modes", nargs="+", choices=("terminal", "milestones"),
                        default=["milestones"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--calls", type=int, default=500)
    parser.add_argument("--restart-after", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("results/ctf_causal_pilot"))
    args = parser.parse_args()
    if args.calls < 1 or args.restart_after < 1 or any(level < 1 for level in args.levels):
        parser.error("calls, restart-after, and levels must be positive")
    settings = {"levels": args.levels, "instance_seeds": args.instance_seeds,
                "optimizer_seeds": args.optimizer_seeds, "reward_modes": args.modes,
                "methods": args.methods, "evaluator_call_cap": args.calls,
                "restart_after": args.restart_after,
                "constructor": f"structured {len(STRATEGY_SIZES)}-slot shared policy",
                "success": "evaluator success flag", "confidence_interval": "95% Wilson"}
    args.output.mkdir(parents=True, exist_ok=True)
    settings_path = args.output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("output contains a different pilot configuration")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    rows = []
    for levels in args.levels:
        for instance_seed in args.instance_seeds:
            for mode in args.modes:
                scenario = Scenario(levels, instance_seed, mode)
                for method in args.methods:
                    for seed in args.optimizer_seeds:
                        rows.append(run_one(method, scenario, seed, args.calls,
                                            args.restart_after))
    write_csv(args.output / "per_seed.csv", rows)
    summary = summarize(rows)
    write_csv(args.output / "summary.csv", summary)
    for row in summary:
        print(f"hosts={row['hosts']} mode={row['reward_mode']} "
              f"{row['method']}: {row['solved']}/{row['seeds']} "
              f"median_level={row['median_best_level']} "
              f"median_artifacts={row['median_best_artifacts']}")


if __name__ == "__main__":
    main()
