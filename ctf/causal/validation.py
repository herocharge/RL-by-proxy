"""Feasibility witness; search modules must not import this file or hidden maps."""
from __future__ import annotations

import argparse
import json

from .dsl import Action, Condition, Program, Rule
from .env import Scenario, _instance, evaluate


def _rule(action: Action, *conditions: Condition) -> Rule:
    return Rule(tuple(conditions), action)


def witness(scenario: Scenario) -> Program:
    """Build an instance-specific feasibility program from hidden maps."""
    hidden = _instance(scenario)
    yes = lambda fact: Condition(fact)
    no = lambda fact: Condition(fact, False)
    rules = [
        _rule(Action("collect"), yes("at_goal")),
        _rule(Action("move_forward"), yes("at_hub"), yes("gate_open")),
        _rule(Action("open_gate"), yes("at_hub"), yes("left_done"), yes("right_done")),
        _rule(Action("move_right"), yes("at_hub"), yes("left_done")),
        _rule(Action("move_left"), yes("at_hub"), yes("right_done")),
        _rule(Action("probe_hub_a"), yes("at_hub"), no("hub_a_known")),
        _rule(Action("probe_hub_b"), yes("at_hub"), no("hub_b_known")),
    ]
    rules.extend(_rule(Action("move_left"), yes("at_hub"),
                       yes(f"hub_a_{a}"), yes(f"hub_b_{b}"))
                 for a in range(2) for b in range(2)
                 if hidden.source_sides[2 * a + b] == 0)
    rules.append(_rule(Action("move_right"), yes("at_hub")))
    rules.extend((
        _rule(Action("move_back"), yes("at_branch"), yes("branch_done")),
        _rule(Action("collect"), yes("at_branch"), yes("root")),
        _rule(Action("collect"), yes("at_branch"), yes("user"), yes("stash")),
        _rule(Action("inspect_local"), yes("at_branch"), yes("user"),
              no("local_known")),
    ))
    rules.extend(_rule(Action("prepare", hidden.prepare_options[3 * a + b]),
                       yes(f"local_a_{a}"), yes(f"local_b_{b}"), no("prepared"))
                 for a in range(3) for b in range(3))
    rules.extend(_rule(Action("escalate", hidden.escalation_methods[3 * a + b]),
                       yes(f"local_a_{a}"), yes(f"local_b_{b}"), yes("prepared"))
                 for a in range(3) for b in range(3))
    rules.extend((
        _rule(Action("scan"), yes("at_branch"), no("service_known")),
        _rule(Action("inspect_config"), yes("at_branch"), no("config_known")),
    ))
    rules.extend(_rule(Action("enter", hidden.entry_methods[3 * service + config]),
                       yes(f"service_{service}"), yes(f"config_{config}"))
                 for service in range(3) for config in range(3))
    return Program(tuple(rules), Action("scan"))


def validate(levels=(1, 2, 4, 8), instance_seeds=(0, 1, 2)) -> list[dict]:
    rows = []
    for depth in levels:
        for seed in instance_seeds:
            scenario = Scenario(depth, seed)
            program = witness(scenario)
            result = evaluate(program, scenario=scenario, trace=True)
            repeat = evaluate(program, scenario=scenario)
            row = {"levels": depth, "hosts": scenario.num_hosts,
                   "instance_seed": seed, "rules": len(program.rules),
                   "success": result.success, "steps": result.steps,
                   "step_limit": scenario.max_steps,
                   "artifacts": result.artifacts_collected,
                   "deterministic": (result.reward, result.success, result.steps) ==
                                    (repeat.reward, repeat.success, repeat.steps)}
            if not (result.success and row["deterministic"] and
                    result.artifacts_collected == 2 * depth and
                    result.steps < scenario.max_steps):
                raise AssertionError(f"infeasible scenario: {row}")
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--instance-seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    print(json.dumps(validate(args.levels, args.instance_seeds), indent=2))


if __name__ == "__main__":
    main()
