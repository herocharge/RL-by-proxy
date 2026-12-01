"""Check whether REINFORCE wins require its parameter updates."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .dsl import segments_for_hosts, sizes_for_segments
from .env import ChainSpec, evaluate
from .metrics import CountingEvaluator, wilson, write_csv
from .reinforce import Reinforce


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=int, default=2000)
    parser.add_argument("--hosts", type=int, nargs="+", default=[12, 24])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--output", type=Path, default=ROOT / "results/ctf_call_capped")
    args = parser.parse_args()
    if args.calls < 1:
        parser.error("--calls must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {"calls": args.calls, "hosts": args.hosts, "seeds": args.seeds,
                "reward_mode": "periodic", "parameter_updates": False,
                "wall_time_limit": None, "observation": "same initialized REINFORCE sampler, no optimizer steps"}
    settings_path = args.output / "frozen_reinforce_settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("frozen check output has different settings")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    output_path = args.output / "frozen_reinforce_per_seed.csv"
    if output_path.exists():
        with output_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = []
    completed = {(int(row["hosts"]), int(row["seed"])) for row in rows}
    for hosts in args.hosts:
        spec = ChainSpec(hosts, deep_reward_mode="periodic")
        sizes = sizes_for_segments(segments_for_hosts(hosts))
        for seed in args.seeds:
            if (hosts, seed) in completed:
                continue
            start = time.perf_counter()
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.set_num_threads(1)
            learner = Reinforce(sizes=sizes)
            evaluator = CountingEvaluator(args.calls, lambda p: evaluate(p, spec=spec))
            first_success = None
            best_return = float("-inf")
            best_depth = 0
            for _ in range(args.calls):
                with torch.no_grad():
                    program, _, _ = learner.network.sample()
                result = evaluator(program)
                best_return = max(best_return, result.reward)
                best_depth = max(best_depth, result.furthest_host)
                if result.success and first_success is None:
                    first_success = evaluator.calls
            rows.append({"hosts": hosts, "seed": seed, "reward_mode": "periodic",
                         "evaluator_calls": evaluator.calls, "first_success_call": first_success,
                         "success": first_success is not None, "best_return": best_return,
                         "best_furthest_host": best_depth,
                         "total_wall_seconds": time.perf_counter() - start})
            write_csv(output_path, rows)
            completed.add((hosts, seed))
        subset = [row for row in rows if int(row["hosts"]) == hosts]
        solved = sum(str(row["success"]) == "True" for row in subset)
        low, high = wilson(solved, len(subset))
        print(f"hosts={hosts}: frozen sampler {solved}/{len(subset)} solved, "
              f"95% CI {low:.3f}-{high:.3f}, "
              f"median wall {statistics.median(float(row['total_wall_seconds']) for row in subset):.2f}s",
              flush=True)


if __name__ == "__main__":
    main()
