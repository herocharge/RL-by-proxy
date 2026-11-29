"""Decision-list playbooks for the service-typed, variable-size network.

Initial access requires matching the exploit to the host's service, but WHICH
exploit works on which service is scrambled per target (a hidden permutation;
see net_env). `scan` reveals a host's service; the playbook must then fire the
exploit that this target's configuration makes effective. Six (predicate,
action) rules + a default. Seven boolean sensors (0-6) and their negations
(7-13) make 14 predicates.
"""
from __future__ import annotations

from dataclasses import dataclass
import random

NUM_SERVICES = 3
SENSORS = ("scanned_here", "shell_here", "root_here", "frontier_open",
           "svc_is_0", "svc_is_1", "svc_is_2")
PREDICATES = SENSORS + tuple("not_" + s for s in SENSORS)
ACTIONS = ("scan", "exploit_0", "exploit_1", "exploit_2", "advance", "escalate")
NUM_PRED = len(PREDICATES)   # 14
NUM_ACT = len(ACTIONS)       # 6
NUM_RULES = 6
SIZES = tuple(([NUM_PRED, NUM_ACT] * NUM_RULES) + [NUM_ACT])   # length 13


@dataclass(frozen=True)
class Program:
    choices: tuple[int, ...]

    def __post_init__(self):
        if len(self.choices) != len(SIZES) or any(not 0 <= x < SIZES[i] for i, x in enumerate(self.choices)):
            raise ValueError("invalid program components")

    @property
    def id(self):
        return "-".join(map(str, self.choices))

    def text(self):
        return "\n".join(
            [f"IF {PREDICATES[self.choices[2*i]]} -> {ACTIONS[self.choices[2*i+1]]}" for i in range(NUM_RULES)]
            + [f"ELSE -> {ACTIONS[self.choices[-1]]}"]
        )

    def act(self, obs: tuple[bool, ...]) -> tuple[int, int]:
        for i in range(NUM_RULES):
            p = self.choices[2*i]
            if (obs[p] if p < len(SENSORS) else not obs[p - len(SENSORS)]):
                return self.choices[2*i+1], i
        return self.choices[-1], NUM_RULES


def random_program(rng: random.Random) -> Program:
    return Program(tuple(rng.randrange(n) for n in SIZES))


def mutate(program: Program, rng: random.Random) -> Program:
    i = rng.randrange(len(SIZES))
    choices = list(program.choices)
    choices[i] = (choices[i] + rng.randrange(1, SIZES[i])) % SIZES[i]
    return Program(tuple(choices))
