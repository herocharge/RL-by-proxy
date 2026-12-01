"""Vary deeper checkpoint spacing at a fixed total reward and wall-time cap."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
from pathlib import Path

from .env import ChainSpec
from .metrics import wilson, write_csv
from .scaling_study import run_one
from .search import STUDY_METHODS


ROOT = Path(__file__).resolve().parents[1]
MODES = ("none", "late", "periodic", "dense")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(rows, hosts, methods):
    output = []
    for n in hosts:
        for mode in MODES:
            for method in methods:
                subset = [row for row in rows if int(row["hosts"]) == n
                          and row["reward_mode"] == mode and row["method"] == method]
                if not subset:
                    continue
                solved = [row for row in subset if str(row["success"]) == "True"]
                lower, upper = wilson(len(solved), len(subset))
                times = [float(row["first_success_seconds"]) for row in solved]
                output.append({"hosts": n, "reward_mode": mode, "method": method,
                               "seeds": len(subset), "solved": len(solved),
                               "fraction": len(solved)/len(subset),
                               "ci95_lower": lower, "ci95_upper": upper,
                               "median_first_success_seconds": statistics.median(times) if times else None,
                               "median_best_return": statistics.median(float(row["best_return"])
                                                                        for row in subset),
                               "median_evaluator_calls": statistics.median(int(row["evaluator_calls"])
                                                                         for row in subset),
                               "median_proposals": statistics.median(int(row["candidate_proposals"])
                                                                     for row in subset),
                               "median_best_depth": statistics.median(int(row["best_furthest_host"])
                                                                      for row in subset)})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--hosts", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--methods", nargs="+", choices=STUDY_METHODS, default=list(STUDY_METHODS))
    parser.add_argument("--output", type=Path, default=ROOT / "results/ctf_reward_sparsity")
    parser.add_argument("--baseline", type=Path, default=ROOT / "results/ctf_scaling")
    args = parser.parse_args()
    baseline_settings = json.loads((args.baseline / "settings.json").read_text())
    if baseline_settings["seconds_per_method_seed"] != args.seconds:
        parser.error("baseline time cap differs")
    if not set(args.hosts).issubset(baseline_settings["hosts"]) or not set(args.seeds).issubset(baseline_settings["seeds"]):
        parser.error("baseline does not contain all requested hosts and seeds")
    if not set(args.methods).issubset(baseline_settings["methods"]):
        parser.error("baseline does not contain all requested methods")
    settings = {"seconds_per_method_seed": args.seconds, "hosts": args.hosts,
                "seeds": args.seeds, "methods": args.methods,
                "reward_modes": list(MODES), "deep_reward_total": 0.4,
                "baseline_sparse_results": str(args.baseline.resolve()),
                "baseline_note": "none has no deeper bonus; other modes share 0.4 total deeper reward",
                "checkpoints": {str(n): {mode: list(ChainSpec(n, deep_reward_mode=mode).deep_checkpoints)
                                         for mode in MODES} for n in args.hosts},
                "python": platform.python_version()}
    args.output.mkdir(parents=True, exist_ok=True)
    settings_path = args.output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("output directory contains a different reward study configuration")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    metrics_path = args.output / "per_seed.csv"
    rows = read_csv(metrics_path) if metrics_path.exists() else []
    completed = {(int(row["hosts"]), row["reward_mode"], row["method"], int(row["seed"]))
                 for row in rows}
    if not rows:
        for row in read_csv(args.baseline / "per_seed.csv"):
            key = (int(row["hosts"]), row["method"], int(row["seed"]))
            if key[0] in args.hosts and key[1] in args.methods and key[2] in args.seeds:
                row["reward_mode"] = "none"
                rows.append(row)
                completed.add((key[0], "none", key[1], key[2]))
        write_csv(metrics_path, rows)
    # Import overhead is outside the per-seed clock; model creation remains inside.
    if "reinforce" in args.methods:
        import numpy, torch  # noqa: F401
    for hosts in args.hosts:
        for seed in args.seeds:
            for method in args.methods:
                for mode in MODES[1:]:
                    key = (hosts, mode, method, seed)
                    if key in completed:
                        continue
                    row, events = run_one(hosts, method, seed, args.seconds, reward_mode=mode)
                    rows.append(row)
                    write_csv(metrics_path, rows)
                    if events:
                        write_csv(args.output / "events" / f"{mode}_h{hosts}_s{seed}_{method}.csv", events)
                    completed.add(key)
                    print(f"hosts={hosts} mode={mode} seed={seed} {method}: "
                          f"success={row['success']} depth={row['best_furthest_host']} "
                          f"calls={row['evaluator_calls']} elapsed={row['elapsed_seconds']:.2f}s", flush=True)
    write_csv(args.output / "summary.csv", summarize(rows, args.hosts, args.methods))


if __name__ == "__main__":
    main()
