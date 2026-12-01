"""Feasibility witnesses, kept separate from candidate-generation modules."""
from __future__ import annotations

import argparse
import json

from .dsl import Action, Condition, Program, Rule
from .env import Scenario, evaluate


def _rule(action: Action, *conditions: Condition) -> Rule:
    return Rule(tuple(conditions), action)


def witness() -> Program:
    """One shared policy: use evidence, then obtain access and a route."""
    yes = lambda name: Condition(name)
    no = lambda name: Condition(name, False)
    prefix = (
        _rule(Action("pivot"), yes("route_ready")),
        _rule(Action("collect"), yes("root")),
        _rule(Action("inspect_local"), yes("user"), no("local_known")),
        _rule(Action("collect"), yes("user"), yes("user_leak")),
        _rule(Action("escalate", 0), yes("user"), yes("local_0")),
        _rule(Action("escalate", 1), yes("user"), yes("local_1")),
        _rule(Action("escalate", 2), yes("user"), yes("local_2")),
        _rule(Action("scan"), no("service_known")),
        _rule(Action("inspect_config"), no("config_known")),
    )
    entry_rules = tuple(_rule(Action("enter", (service + config) % 3),
                              yes(f"service_{service}"), yes(f"config_{config}"))
                        for service in range(3) for config in range(3))
    return Program(prefix + entry_rules, Action("scan"))


def validate(hosts=(3, 6, 12, 24), instance_seeds=(0, 1, 2)) -> list[dict]:
    program = witness()
    rows = []
    for count in hosts:
        for seed in instance_seeds:
            scenario = Scenario(count, seed)
            result = evaluate(program, scenario=scenario, trace=True)
            repeat = evaluate(program, scenario=scenario)
            row = {"hosts": count, "instance_seed": seed,
                   "success": result.success, "steps": result.steps,
                   "max_steps": scenario.max_steps,
                   "reward": result.reward, "deterministic":
                   (result.reward, result.success, result.steps) ==
                   (repeat.reward, repeat.success, repeat.steps),
                   "user_level_shortcuts": sum(record["feedback"] == "route_collected"
                                               and record["observation"]["access"] == 1
                                               for record in result.trace)}
            if not row["success"] or not row["deterministic"]:
                raise AssertionError(f"infeasible scenario: {row}")
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hosts", nargs="+", type=int, default=[3, 6, 12, 24])
    parser.add_argument("--instance-seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    print(json.dumps(validate(args.hosts, args.instance_seeds), indent=2))


if __name__ == "__main__":
    main()
