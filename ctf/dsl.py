"""Decision-list playbooks for the CTF network environment.

Each three-host segment has a nine-component, four-rule-plus-default decision
list. The three-host instance uses one list, preserving the committed baseline.
A rule tests one predicate over the current observation; the first matching
rule emits its action. Longer chains have one list per three-host segment.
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
HOSTS_PER_SEGMENT = 3


def segments_for_hosts(num_hosts: int) -> int:
    if num_hosts < 3:
        raise ValueError("CTF chains need at least three hosts")
    return (num_hosts + HOSTS_PER_SEGMENT - 1) // HOSTS_PER_SEGMENT


def sizes_for_segments(segments: int) -> tuple[int, ...]:
    if segments < 1:
        raise ValueError("segments must be positive")
    return SIZES * segments


@dataclass(frozen=True)
class Program:
    choices: tuple[int, ...]

    def __post_init__(self):
        if (not self.choices or len(self.choices) % len(SIZES)
                or any(not 0 <= x < SIZES[i % len(SIZES)] for i, x in enumerate(self.choices))):
            raise ValueError("invalid program components")

    @property
    def segments(self) -> int:
        return len(self.choices) // len(SIZES)

    @property
    def id(self):
        return "-".join(map(str, self.choices))

    def text(self):
        blocks = []
        for segment in range(self.segments):
            offset = segment * len(SIZES)
            rules = [f"IF {PREDICATES[self.choices[offset+2*i]]} -> {ACTIONS[self.choices[offset+2*i+1]]}"
                     for i in range(4)]
            rules.append(f"ELSE -> {ACTIONS[self.choices[offset+8]]}")
            blocks.append("\n".join(rules))
        return "\n\n".join(blocks)

    def act(self, obs: tuple[bool, bool, bool, bool], host: int = 0) -> tuple[int, int]:
        offset = min(host // HOSTS_PER_SEGMENT, self.segments - 1) * len(SIZES)
        for i in range(4):
            p = self.choices[offset+2*i]
            if (obs[p] if p < len(SENSORS) else not obs[p - len(SENSORS)]):
                return self.choices[offset+2*i+1], i
        return self.choices[offset+8], 4


def random_program(rng: random.Random, segments: int = 1) -> Program:
    return Program(tuple(rng.randrange(n) for n in sizes_for_segments(segments)))


def mutate(program: Program, rng: random.Random) -> Program:
    i = rng.randrange(len(program.choices))
    choices = list(program.choices)
    size = SIZES[i % len(SIZES)]
    choices[i] = (choices[i] + rng.randrange(1, size)) % size
    return Program(tuple(choices))
