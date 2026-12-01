"""Search under an evaluator-call ceiling with no wall-clock limit."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import time
from pathlib import Path

from .env import ChainSpec
from .metrics import wilson, write_csv
from .scaling_study import run_one
from .search import (CEM_BATCH, CEM_ELITE_FRACTION, CEM_SMOOTHING,
                     RESTART_AFTER, STUDY_METHODS)


ROOT = Path(__file__).resolve().parents[1]
MODES = ("late", "periodic", "dense")
THRESHOLDS = (100, 250, 500, 1000, 2000)


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(rows, hosts, modes, methods, thresholds):
    summary, curve = [], []
    for host_count in hosts:
        for mode in modes:
            for method in methods:
                subset = [row for row in rows if int(row["hosts"]) == host_count
                          and row["reward_mode"] == mode and row["method"] == method]
                if not subset:
                    continue
                solved = [row for row in subset if str(row["success"]) == "True"]
                lower, upper = wilson(len(solved), len(subset))
                summary.append({
                    "hosts": host_count, "reward_mode": mode, "method": method,
                    "seeds": len(subset), "solved": len(solved),
                    "fraction": len(solved) / len(subset),
                    "ci95_lower": lower, "ci95_upper": upper,
                    "median_best_return": statistics.median(float(row["best_return"]) for row in subset),
                    "median_best_depth": statistics.median(int(row["best_furthest_host"])
                                                           for row in subset),
                    "median_evaluator_calls": statistics.median(int(row["evaluator_calls"])
                                                                for row in subset),
                    "median_candidate_proposals": statistics.median(int(row["candidate_proposals"])
                                                                      for row in subset),
                    "median_elapsed_seconds": statistics.median(float(row["total_wall_seconds"])
                                                                  for row in subset),
                    "runs_at_call_cap": sum(int(row["evaluator_calls"]) == int(row["evaluator_cap"])
                                            for row in subset),
                })
                for threshold in thresholds:
                    successes = sum(row["first_success_call"] not in ("", None)
                                    and int(row["first_success_call"]) <= threshold for row in subset)
                    low, high = wilson(successes, len(subset))
                    curve.append({
                        "hosts": host_count, "reward_mode": mode, "method": method,
                        "evaluator_calls": threshold, "seeds": len(subset),
                        "solved": successes, "fraction": successes / len(subset),
                        "ci95_lower": low, "ci95_upper": high,
                        "runs_below_threshold": sum(int(row["evaluator_calls"]) < threshold
                                                    for row in subset),
                    })
    return summary, curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=int, default=2000)
    parser.add_argument("--hosts", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--methods", nargs="+", choices=STUDY_METHODS,
                        default=[method for method in STUDY_METHODS
                                 if method != "hill_trace_cache"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/ctf_call_capped")
    args = parser.parse_args()
    if args.calls < 1:
        parser.error("--calls must be positive")
    if len(set(args.hosts)) != len(args.hosts) or len(set(args.modes)) != len(args.modes) \
            or len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        parser.error("hosts, modes, seeds, and methods must have unique values")
    thresholds = tuple(value for value in THRESHOLDS if value <= args.calls)
    if args.calls not in thresholds:
        thresholds += (args.calls,)
    # Load Torch before each run; whole-run time is measured around run_one below.
    if "reinforce" in args.methods:
        import numpy, torch  # noqa: F401
    settings = {
        "evaluator_call_cap": args.calls, "seconds_per_method_seed": None,
        "hosts": args.hosts, "reward_modes": args.modes, "seeds": args.seeds,
        "methods": args.methods, "thresholds": list(thresholds),
        "reward_total": 0.4,
        "checkpoints": {str(n): {mode: list(ChainSpec(n, deep_reward_mode=mode).deep_checkpoints)
                                 for mode in args.modes} for n in args.hosts},
        "step_limit": {str(n): ChainSpec(n).max_steps for n in args.hosts},
        "restart_after_failures": RESTART_AFTER,
        "cem_batch_size": CEM_BATCH, "cem_elite_fraction": CEM_ELITE_FRACTION,
        "cem_uniform_smoothing": CEM_SMOOTHING,
        "behavior_grouping": "recomputed and included in each method-seed wall time",
        "accounting": "every actual evaluator call counts, including repeats and training",
        "clock": "time.perf_counter around each complete run; no wall-clock limit",
        "confidence_interval": "two-sided 95% Wilson score",
        "python": platform.python_version(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    settings_path = args.output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("output directory contains a different capped-study configuration")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    metrics_path = args.output / "per_seed.csv"
    rows = read_csv(metrics_path) if metrics_path.exists() else []
    completed = {(int(row["hosts"]), row["reward_mode"], row["method"], int(row["seed"]))
                 for row in rows}
    for host_count in args.hosts:
        for mode in args.modes:
            for method in args.methods:
                for seed in args.seeds:
                    key = (host_count, mode, method, seed)
                    if key in completed:
                        continue
                    start = time.perf_counter()
                    row, events = run_one(host_count, method, seed, None,
                                          reward_mode=mode, budget=args.calls)
                    row["total_wall_seconds"] = time.perf_counter() - start
                    row["evaluator_cap"] = args.calls
                    row["stop_reason"] = ("evaluator_call_cap" if row["evaluator_calls"] == args.calls
                                          else "search_exhausted")
                    rows.append(row)
                    write_csv(metrics_path, rows)
                    if events:
                        write_csv(args.output / "events" /
                                  f"{mode}_h{host_count}_s{seed}_{method}.csv", events)
                    completed.add(key)
                subset = [row for row in rows if int(row["hosts"]) == host_count
                          and row["reward_mode"] == mode and row["method"] == method]
                print(f"hosts={host_count} mode={mode} {method}: "
                      f"{sum(str(row['success']) == 'True' for row in subset)}/{len(subset)} solved; "
                      f"median calls={statistics.median(int(row['evaluator_calls']) for row in subset)}",
                      flush=True)
    summary, curve = summarize(rows, args.hosts, args.modes, args.methods, thresholds)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "success_curve.csv", curve)


if __name__ == "__main__":
    main()
