"""A compact grammar for a strong, nonlearned construction baseline.

The grammar supplies the prerequisite workflow but does not encode which entry
or escalation method works. Its categorical choices are shared by all hosts.
"""
from __future__ import annotations

from dataclasses import dataclass
import random

from .dsl import Action, Condition, Program, Rule


ENTRY_CONTEXTS = tuple((service, config)
                       for service in range(3) for config in range(3))
STRATEGY_SIZES = (3,) * len(ENTRY_CONTEXTS) + (3,) * 3 + (2,)


def _rule(action: Action, *conditions: Condition) -> Rule:
    return Rule(tuple(conditions), action)


@dataclass(frozen=True)
class Strategy:
    """Nine public-evidence choices, three local choices, one route choice."""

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
            _rule(Action("pivot"), yes("route_ready")),
            _rule(Action("collect"), yes("root")),
            _rule(Action("inspect_local"), yes("user"), no("local_known")),
        ]
        if self.choices[-1]:
            rules.append(_rule(Action("collect"), yes("user"), yes("user_leak")))
        rules.extend(_rule(Action("escalate", self.choices[9 + clue]),
                           yes("user"), yes(f"local_{clue}"))
                     for clue in range(3))
        rules.extend((
            _rule(Action("scan"), no("service_known")),
            _rule(Action("inspect_config"), no("config_known")),
        ))
        rules.extend(_rule(Action("enter", self.choices[index]),
                           yes(f"service_{service}"), yes(f"config_{config}"))
                     for index, (service, config) in enumerate(ENTRY_CONTEXTS))
        return Program(tuple(rules), Action("scan"))


def random_strategy(rng: random.Random) -> Strategy:
    return Strategy(tuple(rng.randrange(size) for size in STRATEGY_SIZES))


def mutate(strategy: Strategy, rng: random.Random) -> Strategy:
    slot = rng.randrange(len(STRATEGY_SIZES))
    choices = list(strategy.choices)
    size = STRATEGY_SIZES[slot]
    choices[slot] = (choices[slot] + rng.randrange(1, size)) % size
    return Strategy(tuple(choices))
