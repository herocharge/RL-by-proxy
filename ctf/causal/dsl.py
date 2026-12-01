"""Stateless, shared decision lists over an observable investigation notebook."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import random


FACTS = (
    "at_hub", "at_branch", "at_left", "at_right", "at_goal",
    "hub_a_known", "hub_a_0", "hub_a_1",
    "hub_b_known", "hub_b_0", "hub_b_1",
    "left_done", "right_done", "branch_done", "key_ready", "gate_open",
    "service_known", "service_0", "service_1", "service_2",
    "config_known", "config_0", "config_1", "config_2",
    "user", "root", "local_known",
    "local_a_0", "local_a_1", "local_a_2",
    "local_b_0", "local_b_1", "local_b_2",
    "stash", "prepared", "prep_0", "prep_1",
    "feedback_no_progress", "feedback_evidence_found", "feedback_moved",
    "feedback_access_granted", "feedback_prepared", "feedback_privileged",
    "feedback_artifact_collected", "feedback_gate_opened",
)
MAX_RULES = 48


@dataclass(frozen=True)
class Observation:
    host: int
    level: int
    levels: int
    location: str                    # "hub", "left", "right", or "goal"
    hub_a: int | None = None         # public route clue, 0 or 1 once probed
    hub_b: int | None = None
    left_done: bool = False
    right_done: bool = False
    branch_done: bool = False
    key_ready: bool = False
    gate_open: bool = False
    service: int | None = None       # 0, 1, or 2 once scanned
    config: int | None = None        # 0, 1, or 2 once inspected
    access: int = 0                  # 0=none, 1=user, 2=root
    local_a: int | None = None       # 0, 1, or 2 once inspected
    local_b: int | None = None
    stash: bool | None = None
    prepared: int | None = None      # chosen preparation, 0 or 1
    last_feedback: str = "start"

    def fact(self, name: str) -> bool:
        if name not in FACTS:
            raise ValueError(f"unknown observation fact: {name}")
        return self._facts[name]

    @cached_property
    def _facts(self) -> dict[str, bool]:
        return {
            "at_hub": self.location == "hub",
            "at_branch": self.location in ("left", "right"),
            "at_left": self.location == "left",
            "at_right": self.location == "right",
            "at_goal": self.location == "goal",
            "hub_a_known": self.hub_a is not None,
            "hub_a_0": self.hub_a == 0,
            "hub_a_1": self.hub_a == 1,
            "hub_b_known": self.hub_b is not None,
            "hub_b_0": self.hub_b == 0,
            "hub_b_1": self.hub_b == 1,
            "left_done": self.left_done,
            "right_done": self.right_done,
            "branch_done": self.branch_done,
            "key_ready": self.key_ready,
            "gate_open": self.gate_open,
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
            "local_known": self.local_a is not None and self.local_b is not None,
            "local_a_0": self.local_a == 0,
            "local_a_1": self.local_a == 1,
            "local_a_2": self.local_a == 2,
            "local_b_0": self.local_b == 0,
            "local_b_1": self.local_b == 1,
            "local_b_2": self.local_b == 2,
            "stash": self.stash is True,
            "prepared": self.prepared is not None,
            "prep_0": self.prepared == 0,
            "prep_1": self.prepared == 1,
            "feedback_no_progress": self.last_feedback == "no_progress",
            "feedback_evidence_found": self.last_feedback == "evidence_found",
            "feedback_moved": self.last_feedback == "moved",
            "feedback_access_granted": self.last_feedback == "access_granted",
            "feedback_prepared": self.last_feedback == "prepared",
            "feedback_privileged": self.last_feedback == "privileged",
            "feedback_artifact_collected": self.last_feedback == "artifact_collected",
            "feedback_gate_opened": self.last_feedback == "gate_opened",
        }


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
    option: int | None = None

    def __post_init__(self):
        if self.verb in ("enter", "escalate"):
            if self.option not in (0, 1, 2):
                raise ValueError(f"{self.verb} needs option 0, 1, or 2")
        elif self.verb == "prepare":
            if self.option not in (0, 1):
                raise ValueError("prepare needs option 0 or 1")
        elif self.verb in ("probe_hub_a", "probe_hub_b", "move_left", "move_right",
                           "move_back", "open_gate", "move_forward", "scan",
                           "inspect_config", "inspect_local", "collect"):
            if self.option is not None:
                raise ValueError(f"{self.verb} takes no option")
        else:
            raise ValueError(f"unknown action: {self.verb}")

    def __str__(self) -> str:
        return self.verb if self.option is None else f"{self.verb}({self.option})"


ACTIONS = tuple(Action(verb) for verb in (
    "probe_hub_a", "probe_hub_b", "move_left", "move_right", "move_back",
    "open_gate", "move_forward", "scan", "inspect_config",
)) + tuple(Action("enter", option) for option in range(3)) + (
    Action("inspect_local"),
) + tuple(Action("prepare", option) for option in range(2)) + tuple(
    Action("escalate", option) for option in range(3)) + (Action("collect"),)
CONDITIONS = tuple(Condition(name, expected)
                   for name in FACTS for expected in (True, False))
GUARD_CHOICES = (None,) + CONDITIONS


@dataclass(frozen=True)
class Rule:
    conditions: tuple[Condition, ...]
    action: Action

    def __post_init__(self):
        if len(self.conditions) > 3:
            raise ValueError("a rule may test at most three facts")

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
        sizes = slot_sizes(rule_count)
        if len(choices) != len(sizes) or any(not 0 <= value < size
                                               for value, size in zip(choices, sizes)):
            raise ValueError("invalid categorical program")
        rules = []
        for index in range(rule_count):
            first, second, third, action = choices[4 * index:4 * index + 4]
            guard = tuple(item for item in (GUARD_CHOICES[first], GUARD_CHOICES[second],
                                            GUARD_CHOICES[third]) if item is not None)
            rules.append(Rule(guard, ACTIONS[action]))
        return cls(tuple(rules), ACTIONS[choices[-1]])


def slot_sizes(rule_count: int = MAX_RULES) -> tuple[int, ...]:
    if not 0 <= rule_count <= MAX_RULES:
        raise ValueError("invalid rule count")
    return (len(GUARD_CHOICES), len(GUARD_CHOICES), len(GUARD_CHOICES),
            len(ACTIONS)) * rule_count + (len(ACTIONS),)


def random_program(rng: random.Random, rule_count: int = MAX_RULES) -> Program:
    return Program.from_choices(tuple(rng.randrange(size) for size in slot_sizes(rule_count)),
                                rule_count)
