"""Validate the CTF network and run equal-budget playbook-optimizer comparisons.

Mirrors experiment.py but targets the three-host boot-to-root simulation.
  python ctf_experiment.py --validate          # feasibility + difficulty check
  python ctf_experiment.py --enumerate          # full program-space enumeration (slow)
  python ctf_experiment.py --budget 500 --seeds 0 1 2 3 4 --output results/ctf
"""
import argparse
import csv
import json
import time
from itertools import product
from pathlib import Path

from ctf_dsl import Program, SIZES, random_program, mutate
from ctf_env import evaluate, REFERENCE, NUM_HOSTS

ROOT = Path(__file__).parent
METHODS = ("random", "hill", "reinforce", "reinforce_trace")


# --- optimizers (same logic as baselines.py, pointed at the CTF modules) -----
def run(method, seed, budget, restart_after=30):
    import random
    random.seed(seed)
    rng = random.Random(seed)
    learner = None
    if method in ("reinforce", "reinforce_trace"):
        import numpy as np, torch
        np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
        if method == "reinforce":
            from ctf_reinforce import Reinforce
            learner = Reinforce()
        else:
            from ctf_reinforce_trace import TraceReinforce
            learner = TraceReinforce()
    rows = []
    best_program, best_reward, best_success = None, float("-inf"), False
    first_success = None
    current_program, current_reward, failures = None, float("-inf"), 0
    start = time.perf_counter()
    for i in range(1, budget + 1):
        if method == "random":
            program = random_program(rng); result = evaluate(program)
        elif method == "hill":
            if current_program is None or failures >= restart_after:
                program = random_program(rng); result = evaluate(program)
                current_program, current_reward, failures = program, result.reward, 0
            else:
                program = mutate(current_program, rng); result = evaluate(program)
                if result.reward > current_reward:
                    current_program, current_reward, failures = program, result.reward, 0
                else:
                    failures += 1
        elif method in ("reinforce", "reinforce_trace"):
            program, result = learner.sample_and_update(evaluate)
        else:
            raise ValueError(method)
        if result.reward > best_reward or (result.reward == best_reward and result.success and not best_success):
            best_program, best_reward, best_success = program, result.reward, result.success
        if result.success and first_success is None:
            first_success = i
        rows.append({"method": method, "seed": seed, "evaluation": i, "program_id": program.id,
                     "choices": program.id, "reward": result.reward, "success": result.success,
                     "best_so_far": best_reward, "best_success": best_success})
    summary = {"method": method, "seed": seed, "budget": budget, "final_best_reward": best_reward,
               "best_success": best_success, "first_success_evaluation": first_success,
               "runtime_seconds": time.perf_counter() - start, "best_program_id": best_program.id,
               "best_program_text": best_program.text()}
    return rows, summary


# --- validation --------------------------------------------------------------
def _short_program_scan(num_rules):
    """Best reward and #successes among programs using only `num_rules` real rules."""
    best, successful, count = float("-inf"), 0, 0
    pred_act = [(p, a) for p in range(SIZES[0]) for a in range(SIZES[1])]
    for rules in product(pred_act, repeat=num_rules):
        for default in range(SIZES[-1]):
            choices = []
            for p, a in rules:
                choices.extend((p, a))
            for _ in range(4 - num_rules):
                choices.extend((0, default))
            choices.append(default)
            r = evaluate(Program(tuple(choices)))
            best = max(best, r.reward); successful += r.success; count += 1
    return {"enumerated": count, "successful": successful, "best_reward": best}


def validate():
    ref = evaluate(REFERENCE, trace=True)
    checkpoints = sum(len(x["milestones_reached"]) for x in ref.trace)
    repeat = evaluate(REFERENCE, trace=True)
    deterministic = (ref.reward, ref.success, ref.steps) == (repeat.reward, repeat.success, repeat.steps)
    small = {str(k): _short_program_scan(k) for k in (1, 2)}
    result = {"hosts": NUM_HOSTS, "reference_program": REFERENCE.id, "reference_text": REFERENCE.text(),
              "reference_reward": ref.reward, "reference_success": ref.success,
              "reference_steps": ref.steps, "reference_checkpoints": checkpoints,
              "deterministic": deterministic, "small_programs": small}
    print(json.dumps(result, indent=2))
    if not (ref.success and checkpoints == 3 and deterministic
            and all(small[str(k)]["successful"] == 0 for k in (1, 2))
            and all(small[str(k)]["best_reward"] < ref.reward for k in (1, 2))):
        raise SystemExit("CTF environment validation failed")
    return result


def enumerate_full(output):
    start = time.perf_counter()
    count = successful = 0
    best_reward, best_program, plateau = float("-inf"), None, 0
    for choices in product(*[range(n) for n in SIZES]):
        r = evaluate(Program(choices))
        count += 1
        successful += r.success
        if abs(r.reward - 0.4) < 1e-9:
            plateau += 1
        if r.reward > best_reward:
            best_reward, best_program = r.reward, Program(choices)
    report = {"programs_enumerated": count, "goal_reaching_programs": successful,
              "goal_reaching_fraction": successful / count, "best_reward": best_reward,
              "example_best_program": best_program.id, "checkpoint_plateau_0p4": plateau,
              "plateau_over_goal_ratio": (plateau / successful) if successful else None,
              "runtime_seconds": time.perf_counter() - start}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--enumerate", action="store_true")
    parser.add_argument("--budget", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ctf")
    args = parser.parse_args()
    validate()
    if args.enumerate:
        enumerate_full(args.output / "full_space_validation.json")
    if args.validate:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    evaluations, summaries = [], []
    for method in METHODS:
        for seed in args.seeds:
            rows, summary = run(method, seed, args.budget)
            evaluations.extend(rows); summaries.append(summary)
            print(f"{method} seed={seed} best={summary['final_best_reward']:.3f} "
                  f"success={summary['best_success']} runtime={summary['runtime_seconds']:.2f}s", flush=True)

    def write_csv(name, rows):
        with (args.output / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    write_csv("all_evaluations.csv", evaluations)
    write_csv("per_seed_metrics.csv", summaries)


if __name__ == "__main__":
    main()
