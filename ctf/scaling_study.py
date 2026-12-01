"""Equal-wall-time search study on scalable deterministic CTF chains.

Example: python -m ctf.scaling_study --seconds 3 --hosts 3 6 12 24
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import time
from pathlib import Path

from .behavior import behavior_groups
from .dsl import segments_for_hosts
from .env import ChainSpec, evaluate
from .metrics import wilson, write_csv
from .search import COMMITTED_METHODS, STUDY_METHODS, run_added, run_legacy


ROOT = Path(__file__).resolve().parents[1]


class ProgressRecorder:
    """Store sparse evaluation samples and every new depth or return record."""

    def __init__(self, host_count: int, setup_seconds: float = 0.0):
        self.host_count = host_count
        self.setup_seconds = setup_seconds
        self.best_depth = -1
        self.best_return = float("-inf")
        self.first_success_seconds = None
        self.events = []

    def __call__(self, elapsed, calls, proposals, program, result):
        elapsed += self.setup_seconds
        new_depth = result.furthest_host > self.best_depth
        new_return = result.reward > self.best_return
        self.best_depth = max(self.best_depth, result.furthest_host)
        self.best_return = max(self.best_return, result.reward)
        first_success = result.success and self.first_success_seconds is None
        if first_success:
            self.first_success_seconds = elapsed
        if calls <= 20 or calls % 100 == 0 or new_depth or new_return or first_success:
            self.events.append({"seconds": elapsed, "evaluator_calls": calls,
                                "candidate_proposals": proposals,
                                "furthest_host": result.furthest_host,
                                "best_furthest_host": self.best_depth,
                                "return": result.reward, "best_return": self.best_return,
                                "success": result.success,
                                "record": new_depth or new_return or first_success})


def run_one(hosts, method, seed, seconds, reward_mode="none", budget=None):
    spec = ChainSpec(hosts, deep_reward_mode=reward_mode)
    segments = segments_for_hosts(hosts)
    evaluate_spec = lambda program, **kwargs: evaluate(program, spec=spec, **kwargs)
    setup_seconds = 0.0
    representatives = None
    if method == "behavior_random":
        representatives, setup_seconds = behavior_groups()
    recorder = ProgressRecorder(hosts, setup_seconds)
    remaining = None if seconds is None else max(0.0, seconds - setup_seconds)
    if method in COMMITTED_METHODS:
        _, result = run_legacy(method, seed, budget, evaluator_fn=evaluate_spec,
                               segments=segments, time_limit_seconds=seconds,
                               observer=recorder, record_rows=False)
        calls = result["evaluator_calls"]
        proposals = calls
        hits = 0
        first_call = result["first_success_evaluation"]
        best_return = result["final_best_reward"]
        success = result["best_success"]
        elapsed = result["runtime_seconds"]
    elif remaining is None or remaining > 0:
        result = run_added(method, seed, budget, representatives,
                           evaluator_fn=evaluate_spec, segments=segments,
                           time_limit_seconds=remaining, observer=recorder)
        calls = result["evaluator_calls"]
        proposals = result["candidate_proposals"]
        hits = result["cache_hits"]
        first_call = result["first_success_evaluation"]
        best_return = result["best_return"]
        success = result["best_success"]
        elapsed = setup_seconds + result["runtime_seconds"]
    else:
        calls = proposals = hits = 0
        first_call = best_return = None
        success = False
        elapsed = setup_seconds
    row = {"hosts": hosts, "segments": segments, "method": method, "seed": seed,
           "reward_mode": reward_mode,
           "time_cap_seconds": seconds, "elapsed_seconds": elapsed,
           "setup_seconds": setup_seconds, "evaluator_calls": calls,
           "candidate_proposals": proposals, "cache_hits": hits,
           "first_success_seconds": recorder.first_success_seconds,
           "first_success_call": first_call, "success": success,
           "best_return": best_return, "best_furthest_host": recorder.best_depth}
    return row, recorder.events


def summarize(rows):
    output = []
    for hosts in sorted({int(row["hosts"]) for row in rows}):
        for method in STUDY_METHODS:
            subset = [row for row in rows if int(row["hosts"]) == hosts and row["method"] == method]
            if not subset:
                continue
            solved = [row for row in subset if str(row["success"]) == "True"]
            lower, upper = wilson(len(solved), len(subset))
            number = lambda row, key: float(row[key])
            returns = [number(row, "best_return") for row in subset if row["best_return"] not in (None, "")]
            output.append({"hosts": hosts, "method": method, "seeds": len(subset),
                           "solved": len(solved), "fraction": len(solved) / len(subset),
                           "ci95_lower": lower, "ci95_upper": upper,
                           "median_first_success_seconds": (statistics.median(number(row, "first_success_seconds")
                                                      for row in solved) if solved else None),
                           "median_evaluator_calls": statistics.median(number(row, "evaluator_calls")
                                                                         for row in subset),
                           "median_proposals": statistics.median(number(row, "candidate_proposals")
                                                                 for row in subset),
                           "median_best_depth": statistics.median(number(row, "best_furthest_host")
                                                                  for row in subset),
                           "median_best_return": statistics.median(returns) if returns else None})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--hosts", type=int, nargs="+", default=[3, 6, 12, 24])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--methods", nargs="+", choices=STUDY_METHODS, default=list(STUDY_METHODS))
    parser.add_argument("--output", type=Path, default=ROOT / "results/ctf_scaling")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    # Load the ML runtime before per-seed clocks begin; model initialization is timed.
    if "reinforce" in args.methods:
        import numpy, torch  # noqa: F401
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {"seconds_per_method_seed": args.seconds, "hosts": args.hosts,
                "seeds": args.seeds, "methods": args.methods,
                "hosts_per_program_segment": 3,
                "step_limit": {str(n): ChainSpec(n).max_steps for n in args.hosts},
                "behavior_grouping": "recomputed and included in each behavior_random time cap",
                "clock": "time.perf_counter; one in-progress evaluation may finish just after deadline",
                "python": platform.python_version()}
    settings_path = args.output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("output directory contains a different scaling-study configuration")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    metrics_path = args.output / "per_seed.csv"
    if metrics_path.exists():
        with metrics_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = []
    completed = {(int(row["hosts"]), row["method"], int(row["seed"])) for row in rows}
    for hosts in args.hosts:
        for seed in args.seeds:
            for method in args.methods:
                key = (hosts, method, seed)
                if key in completed:
                    continue
                row, events = run_one(hosts, method, seed, args.seconds)
                rows.append(row)
                write_csv(metrics_path, rows)
                event_path = args.output / "events" / f"h{hosts}_s{seed}_{method}.csv"
                if events:
                    write_csv(event_path, events)
                completed.add(key)
                print(f"hosts={hosts} seed={seed} {method}: success={row['success']} "
                      f"depth={row['best_furthest_host']} calls={row['evaluator_calls']} "
                      f"proposals={row['candidate_proposals']} elapsed={row['elapsed_seconds']:.2f}s",
                      flush=True)
    write_csv(args.output / "summary.csv", summarize(rows))


if __name__ == "__main__":
    main()
