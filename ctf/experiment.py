"""Command-line entry point for the fixed CTF simulator.

Examples:
  python -m ctf.experiment validate
  python -m ctf.experiment census --output results/ctf
  python -m ctf.experiment run --budget 500 --seeds 0 1 2 3 4 --output results/ctf

Validation and census are separate commands, so their evaluator calls cannot
silently enter a search experiment. The default run uses the three methods in
the committed comparison; --methods can explicitly include reinforce_trace.
"""
import argparse
from pathlib import Path

from .metrics import write_csv
from .search import COMMITTED_METHODS, LEGACY_METHODS, run_legacy
from .validation import REFERENCE, enumerate_full, validate


ROOT = Path(__file__).resolve().parents[1]
METHODS = LEGACY_METHODS  # compatibility for callers of the old module
run = run_legacy       # preserve the original run(method, seed, budget) API


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", choices=("run", "validate", "census"), default="run")
    parser.add_argument("--validate", action="store_true", help="alias for the validate command")
    parser.add_argument("--enumerate", action="store_true", help="alias for the census command")
    parser.add_argument("--budget", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--methods", nargs="+", choices=LEGACY_METHODS,
                        default=list(COMMITTED_METHODS))
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ctf")
    args = parser.parse_args()
    if args.validate or args.command == "validate":
        validate()
        return
    if args.enumerate or args.command == "census":
        enumerate_full(args.output / "full_space_validation.json")
        return
    evaluations, summaries = [], []
    for method in args.methods:
        for seed in args.seeds:
            rows, summary = run(method, seed, args.budget)
            evaluations.extend(rows)
            summaries.append(summary)
            print(f"{method} seed={seed} best={summary['final_best_reward']:.3f} "
                  f"success={summary['best_success']} runtime={summary['runtime_seconds']:.2f}s", flush=True)
    write_csv(args.output / "all_evaluations.csv", evaluations)
    write_csv(args.output / "per_seed_metrics.csv", summaries)


if __name__ == "__main__":
    main()
