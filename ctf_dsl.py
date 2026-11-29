"""Decision-list playbooks for the CTF network environment.

Same nine-component, four-rule-plus-default shape as the maze DSL (dsl.py), so
the random-search, hill-climbing and REINFORCE optimizers reuse it unchanged.
A rule tests one predicate over the attacker's current observation and, if it
holds, emits one kill-chain action; the first matching rule fires.
"""
from __future__ import annotations

from dataclasses import dataclass
import random

# Four boolean sensors describe the attacker's situation on the host it is
# currently operating on, plus one global credential signal. Predicates 0-3 are
# the sensors; 4-7 are their negations.
SENSORS = ("scanned_here", "shell_here", "root_here", "have_usable_cred")
PREDICATES = SENSORS + tuple("not_" + s for s in SENSORS)
# The trimmed kill chain: recon, initial access, lateral movement, escalation.
ACTIONS = ("scan", "exploit", "use_cred", "escalate")
NUM_PRED = len(PREDICATES)   # 8
NUM_ACT = len(ACTIONS)       # 4
# Four (predicate, action) rules + a default action.
SIZES = (NUM_PRED, NUM_ACT, NUM_PRED, NUM_ACT, NUM_PRED, NUM_ACT, NUM_PRED, NUM_ACT, NUM_ACT)


@dataclass(frozen=True)
class Program:
    choices: tuple[int, ...]

    def __post_init__(self):
        if len(self.choices) != 9 or any(not 0 <= x < SIZES[i] for i, x in enumerate(self.choices)):
            raise ValueError("invalid program components")

    @property
    def id(self):
        return "-".join(map(str, self.choices))

    def text(self):
        return "\n".join(
            [f"IF {PREDICATES[self.choices[2*i]]} -> {ACTIONS[self.choices[2*i+1]]}" for i in range(4)]
            + [f"ELSE -> {ACTIONS[self.choices[8]]}"]
        )

    def act(self, obs: tuple[bool, bool, bool, bool]) -> tuple[int, int]:
        for i in range(4):
            p = self.choices[2*i]
            if (obs[p] if p < len(SENSORS) else not obs[p - len(SENSORS)]):
                return self.choices[2*i+1], i
        return self.choices[8], 4


def random_program(rng: random.Random) -> Program:
    return Program(tuple(rng.randrange(n) for n in SIZES))


def mutate(program: Program, rng: random.Random) -> Program:
    i = rng.randrange(9)
    choices = list(program.choices)
    choices[i] = (choices[i] + rng.randrange(1, SIZES[i])) % SIZES[i]
    return Program(tuple(choices))
