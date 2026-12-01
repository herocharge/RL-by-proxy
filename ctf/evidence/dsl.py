"""A shared decision-list policy with two-fact guards and typed actions."""
from __future__ import annotations

from dataclasses import dataclass
import random


FACTS = (
    "service_known", "service_0", "service_1", "service_2",
    "config_known", "config_0", "config_1", "config_2",
    "user", "root", "local_known", "local_0", "local_1", "local_2",
    "user_leak", "route_ready", "final", "wrong_entry", "wrong_escalation",
)
MAX_RULES = 18


@dataclass(frozen=True)
class Observation:
    """Only facts the policy has observed or achieved on the current host."""

    host: int
    num_hosts: int
    service: int | None = None
    config: int | None = None
    access: int = 0
    local_method: int | None = None
    user_leak: bool | None = None
    route_ready: bool = False
    last_feedback: str = "start"

    def fact(self, name: str) -> bool:
        if name not in FACTS:
            raise ValueError(f"unknown observation fact: {name}")
        return {
            "service_known": self.service is not None,
            "service_0": self.service == 0,
            "service_1": self.service == 1,
            "service_2": self.service == 2,
            "config_known": self.config is not None,
            "config_0": self.config == 0,
            "config_1": self.config == 1,
            "config_2": self.config == 2,
            "user": self.access >= 1,
            "root": self.access == 2,
            "local_known": self.local_method is not None,
            "local_0": self.local_method == 0,
            "local_1": self.local_method == 1,
            "local_2": self.local_method == 2,
            "user_leak": self.user_leak is True,
            "route_ready": self.route_ready,
            "final": self.host == self.num_hosts - 1,
            "wrong_entry": self.last_feedback == "wrong_entry",
            "wrong_escalation": self.last_feedback == "wrong_escalation",
        }[name]


@dataclass(frozen=True)
class Condition:
    fact: str
    expected: bool = True

    def __post_init__(self):
        if self.fact not in FACTS:
            raise ValueError(f"unknown observation fact: {self.fact}")

    def matches(self, observation: Observation) -> bool:
        return observation.fact(self.fact) == self.expected

    def __str__(self) -> str:
        return self.fact if self.expected else f"not {self.fact}"


@dataclass(frozen=True)
class Action:
    verb: str
    method: int | None = None

    def __post_init__(self):
        if self.verb in ("enter", "escalate"):
            if self.method not in (0, 1, 2):
                raise ValueError(f"{self.verb} needs method 0, 1, or 2")
        elif self.verb in ("scan", "inspect_config", "inspect_local", "collect", "pivot"):
            if self.method is not None:
                raise ValueError(f"{self.verb} has no method argument")
        else:
            raise ValueError(f"unknown action: {self.verb}")

    def __str__(self) -> str:
        return self.verb if self.method is None else f"{self.verb}({self.method})"


ACTIONS = (
    Action("scan"), Action("inspect_config"), Action("enter", 0),
    Action("enter", 1), Action("enter", 2), Action("inspect_local"),
    Action("escalate", 0), Action("escalate", 1), Action("escalate", 2),
    Action("collect"), Action("pivot"),
)
CONDITIONS = tuple(Condition(name, expected)
                   for name in FACTS for expected in (True, False))
GUARD_CHOICES = (None,) + CONDITIONS


@dataclass(frozen=True)
class Rule:
    conditions: tuple[Condition, ...]
    action: Action

    def __post_init__(self):
        if len(self.conditions) > 2:
            raise ValueError("a rule may test at most two facts")

    def matches(self, observation: Observation) -> bool:
        return all(condition.matches(observation) for condition in self.conditions)


@dataclass(frozen=True)
class Program:
    rules: tuple[Rule, ...]
    default: Action

    def __post_init__(self):
        if len(self.rules) > MAX_RULES:
            raise ValueError(f"at most {MAX_RULES} rules are allowed")

    def act(self, observation: Observation) -> tuple[Action, int]:
        for index, rule in enumerate(self.rules):
            if rule.matches(observation):
                return rule.action, index
        return self.default, len(self.rules)

    def text(self) -> str:
        lines = [f"IF {' and '.join(map(str, rule.conditions)) or 'always'} -> {rule.action}"
                 for rule in self.rules]
        return "\n".join(lines + [f"ELSE -> {self.default}"])

    @classmethod
    def from_choices(cls, choices: tuple[int, ...], rule_count: int = MAX_RULES) -> "Program":
        """Decode fixed categorical slots for CEM or prefix completion."""
        sizes = slot_sizes(rule_count)
        if len(choices) != len(sizes) or any(not 0 <= x < size
                                               for x, size in zip(choices, sizes)):
            raise ValueError("invalid categorical program")
        rules = []
        for index in range(rule_count):
            first, second, action = choices[3 * index:3 * index + 3]
            guard = tuple(item for item in (GUARD_CHOICES[first], GUARD_CHOICES[second])
                          if item is not None)
            rules.append(Rule(guard, ACTIONS[action]))
        return cls(tuple(rules), ACTIONS[choices[-1]])


def slot_sizes(rule_count: int = MAX_RULES) -> tuple[int, ...]:
    if not 0 <= rule_count <= MAX_RULES:
        raise ValueError("invalid rule count")
    return (len(GUARD_CHOICES), len(GUARD_CHOICES), len(ACTIONS)) * rule_count + (len(ACTIONS),)


def random_program(rng: random.Random, rule_count: int = MAX_RULES) -> Program:
    return Program.from_choices(tuple(rng.randrange(size) for size in slot_sizes(rule_count)),
                                rule_count)
