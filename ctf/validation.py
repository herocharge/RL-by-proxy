"""Feasibility checks and exhaustive census, separate from optimizer runs."""
import json
import time
from itertools import product
from pathlib import Path

from .dsl import Program, SIZES
from .env import NUM_HOSTS, evaluate


# A feasibility witness. Search methods do not import this module.
REFERENCE = Program((4, 0, 5, 1, 6, 3, 3, 2, 0))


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
