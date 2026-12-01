"""Workflow-aware search grammar; contains no hidden instance information."""
from __future__ import annotations

from dataclasses import dataclass
import random

from .dsl import Action, Condition, Program, Rule


# Four hub-clue pairs, nine public clue pairs, nine local clue pairs twice.
STRATEGY_SIZES = (2,) * 4 + (3,) * 9 + (2,) * 9 + (3,) * 9


def _rule(action: Action, *conditions: Condition) -> Rule:
    return Rule(tuple(conditions), action)


@dataclass(frozen=True)
class Strategy:
    choices: tuple[int, ...]

    def __post_init__(self):
        if len(self.choices) != len(STRATEGY_SIZES) or any(
                not 0 <= value < size
                for value, size in zip(self.choices, STRATEGY_SIZES)):
            raise ValueError("invalid structured strategy")

    def program(self) -> Program:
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
                     if self.choices[2 * a + b] == 0)
        rules.append(_rule(Action("move_right"), yes("at_hub")))
        rules.extend((
            _rule(Action("move_back"), yes("at_branch"), yes("branch_done")),
            _rule(Action("collect"), yes("at_branch"), yes("root")),
            _rule(Action("collect"), yes("at_branch"), yes("user"), yes("stash")),
            _rule(Action("inspect_local"), yes("at_branch"), yes("user"),
                  no("local_known")),
        ))
        rules.extend(_rule(Action("prepare", self.choices[13 + 3 * a + b]),
                           yes(f"local_a_{a}"), yes(f"local_b_{b}"), no("prepared"))
                     for a in range(3) for b in range(3))
        rules.extend(_rule(Action("escalate", self.choices[22 + 3 * a + b]),
                           yes(f"local_a_{a}"), yes(f"local_b_{b}"), yes("prepared"))
                     for a in range(3) for b in range(3))
        rules.extend((
            _rule(Action("scan"), yes("at_branch"), no("service_known")),
            _rule(Action("inspect_config"), yes("at_branch"), no("config_known")),
        ))
        rules.extend(_rule(Action("enter", self.choices[4 + 3 * service + config]),
                           yes(f"service_{service}"), yes(f"config_{config}"))
                     for service in range(3) for config in range(3))
        return Program(tuple(rules), Action("scan"))


def random_strategy(rng: random.Random) -> Strategy:
    return Strategy(tuple(rng.randrange(size) for size in STRATEGY_SIZES))


def mutate(strategy: Strategy, rng: random.Random) -> Strategy:
    slot = rng.randrange(len(STRATEGY_SIZES))
    choices = list(strategy.choices)
    choices[slot] = (choices[slot] + rng.randrange(1, STRATEGY_SIZES[slot])) % STRATEGY_SIZES[slot]
    return Strategy(tuple(choices))
