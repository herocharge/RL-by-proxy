"""Reproduce and extend the fixed CTF baseline comparison.

Search logic lives in ctf.search; this file only chooses runs and writes metrics.
The census is read only by the post-run summarize command.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .behavior import behavior_groups, behavior_key
from .metrics import wilson, write_csv
from .search import (CEM_BATCH, CEM_ELITE_FRACTION, CEM_SMOOTHING,
                     COMMITTED_METHODS, RESTART_AFTER, STUDY_METHODS,
                     run_added, run_legacy)


ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (100, 250, 500, 1000, 2000)


def reproduce(output):
    summaries = []
    for method in COMMITTED_METHODS:
        for seed in range(5):
            _, summary = run_legacy(method, seed, 500, restart_after=RESTART_AFTER)
            summaries.append(summary)
            print(f"reproduce {method} seed={seed} success={summary['best_success']}", flush=True)
    metric_fields = ("method", "seed", "budget", "final_best_reward", "best_success",
                     "first_success_evaluation", "runtime_seconds")
    write_csv(output / "reproduction_500.csv",
              [{field: row[field] for field in metric_fields} for row in summaries])
    committed = {}
    with (ROOT / "results/ctf/per_seed_metrics.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] in COMMITTED_METHODS:
                committed[(row["method"], int(row["seed"]))] = row
    comparisons = []
    for row in summaries:
        old = committed[(row["method"], row["seed"])]
        old_first = int(old["first_success_evaluation"]) if old["first_success_evaluation"] else None
        comparisons.append({"method": row["method"], "seed": row["seed"],
                            "outcome_match": (row["final_best_reward"] == float(old["final_best_reward"])
                                              and row["best_success"] == (old["best_success"] == "True")
                                              and row["first_success_evaluation"] == old_first
                                              and row["best_program_id"] == old["best_program_id"]),
                            "new_first_success": row["first_success_evaluation"],
                            "committed_first_success": old_first,
                            "new_best_return": row["final_best_reward"],
                            "committed_best_return": old["final_best_reward"],
                            "new_runtime_seconds": row["runtime_seconds"],
                            "committed_runtime_seconds": old["runtime_seconds"]})
    write_csv(output / "reproduction_comparison.csv", comparisons)
    return comparisons


def expand(output):
    representatives, grouping_seconds = behavior_groups()
    behavior_keys = [behavior_key(choices) for choices in representatives]
    print(f"behavior groups={len(representatives)} grouping_seconds={grouping_seconds:.2f}", flush=True)
    rows = []
    for method in STUDY_METHODS:
        for seed in range(30):
            if method in COMMITTED_METHODS:
                _, result = run_legacy(method, seed, 2000, restart_after=RESTART_AFTER)
                row = {"method": method, "seed": seed, "budget": 2000,
                       "evaluator_calls": result["evaluator_calls"],
                       "candidate_proposals": result["evaluator_calls"], "cache_hits": 0,
                       "first_success_evaluation": result["first_success_evaluation"],
                       "best_success": result["best_success"], "best_return": result["final_best_reward"],
                       "runtime_seconds": result["runtime_seconds"], "stop_reason": "evaluator_budget"}
            else:
                row = run_added(method, seed, 2000, representatives, behavior_keys)
            rows.append(row)
            write_csv(output / "per_seed_2000.csv", rows)
            print(f"{method} seed={seed} first={row['first_success_evaluation']} "
                  f"best={row['best_return']:.3f} proposals={row['candidate_proposals']} "
                  f"seconds={row['runtime_seconds']:.2f}", flush=True)
    curves = []
    for method in STUDY_METHODS:
        subset = [row for row in rows if row["method"] == method]
        for threshold in THRESHOLDS:
            solved = sum(row["first_success_evaluation"] is not None
                         and row["first_success_evaluation"] <= threshold for row in subset)
            lower, upper = wilson(solved, len(subset))
            curves.append({"method": method, "evaluator_calls": threshold, "seeds": len(subset),
                           "solved": solved, "fraction": solved/len(subset),
                           "ci95_lower": lower, "ci95_upper": upper})
    write_csv(output / "success_curve_2000.csv", curves)
    settings = {"seeds": list(range(30)), "budget_evaluator_calls": 2000,
                "restart_after_failures": RESTART_AFTER,
                "cem_batch_size": CEM_BATCH, "cem_elite_fraction": CEM_ELITE_FRACTION,
                "cem_uniform_smoothing": CEM_SMOOTHING,
                "cem_tie_break": "seeded random value per batch candidate",
                "behavior_groups": len(representatives), "behavior_grouping_seconds": grouping_seconds,
                "behavior_representative": "first lexicographic DSL program in each group",
                "trace_cache": "match actions on every observation of any evaluated rollout; deterministic reset",
                "confidence_interval": "two-sided 95% Wilson score"}
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


def summarize(output):
    # Deliberately read the census only after optimizer runs have finished.
    census = json.loads((ROOT / "results/ctf/full_space_validation.json").read_text())
    p = census["goal_reaching_fraction"]
    reference = [{"evaluator_calls": k, "success_probability": 1 - (1 - p) ** k,
                  "census_successes": census["goal_reaching_programs"],
                  "census_programs": census["programs_enumerated"]}
                 for k in THRESHOLDS]
    write_csv(output / "uniform_random_reference.csv", reference)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("reproduce", "expand", "summarize"))
    parser.add_argument("--output", type=Path, default=Path("results/ctf_baseline_study"))
    args = parser.parse_args()
    if args.stage == "reproduce":
        reproduce(args.output)
    elif args.stage == "expand":
        expand(args.output)
    else:
        summarize(args.output)


if __name__ == "__main__":
    main()
