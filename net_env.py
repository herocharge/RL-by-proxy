"""Plan-based simulator over a distribution of service-typed network chains.

A target is a linear chain of hosts, each with a d-bit fingerprint (see net_g).
A playbook/plan is one chosen exploit per host; the constructor produces it by
applying its learned g_theta to the recon'd fingerprints. Execution walks the
chain: at each host the plan's exploit either lands (if it is g-correct, with
probability `reliability`) and you advance, or it does not and the run stops.

The result exposes the failure-localization signal the project turns on: the
STOP DEPTH. Hosts before the stop had their exploit land, which (since the wrong
exploit never lands) confirms those chosen exploits were g-correct. The single
stop host is the only ambiguous one: a non-landing there is either the wrong
exploit or a g-correct exploit that misfired. `fail_reason` records which it
really was, for our analysis only -- the learner sees only the stop depth.

Two knobs, deliberately separable (see README): `reliability` drives both the
failure rate and the stop-host ambiguity; chain length (`num_hosts`) drives the
failure rate WITHOUT touching ambiguity. So failure rate and label ambiguity can
be moved somewhat independently.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from net_g import GroundTruthG, random_fingerprint, D_BITS

RELIABILITY_CHOICES = (0.6, 0.8, 1.0)


@dataclass(frozen=True)
class Target:
    fingerprints: tuple[int, ...]   # one d-bit fingerprint per host
    reliability: float

    @property
    def num_hosts(self):
        return len(self.fingerprints)


@dataclass(frozen=True)
class Recon:
    fingerprints: tuple[int, ...]   # revealed bits only (unknown bits zeroed)
    known_mask: tuple[int, ...]     # per host: bitmask of which bits are known


@dataclass
class Result:
    success: bool
    stop_depth: int                 # hosts that landed before the stop; == num_hosts on success
    fail_reason: str | None         # "wrong" | "misfire" | None   (ground truth, analysis only)
    trace: list[dict]


def random_target(rng, min_hosts=3, max_hosts=3, reliability_choices=RELIABILITY_CHOICES, d=D_BITS) -> Target:
    n = rng.randint(min_hosts, max_hosts)
    return Target(tuple(random_fingerprint(rng, d) for _ in range(n)), rng.choice(reliability_choices))


def recon(target: Target, coverage: float = 1.0, seed: int = 0, d: int = D_BITS) -> Recon:
    rng = random.Random((hash(target.fingerprints) ^ (seed * 2654435761)) & 0xFFFFFFFF)
    revealed, masks = [], []
    for fp in target.fingerprints:
        known = 0
        for b in range(d):
            if rng.random() < coverage:
                known |= (1 << b)
        revealed.append(fp & known)
        masks.append(known)
    return Recon(tuple(revealed), tuple(masks))


def evaluate(plan, target: Target, g: GroundTruthG, seed: int = 0) -> Result:
    rng = random.Random(seed)
    trace = []
    for i, fp in enumerate(target.fingerprints):
        e = plan[i]
        correct = (e == g(fp))
        landed = correct and (rng.random() < target.reliability)
        trace.append({"host": i, "exploit": e, "landed": landed})
        if not landed:
            return Result(False, i, "misfire" if correct else "wrong", trace)
    return Result(True, target.num_hosts, None, trace)


def oracle_plan(target: Target, g: GroundTruthG) -> tuple[int, ...]:
    return tuple(g(fp) for fp in target.fingerprints)


def success_rate(plan, target: Target, g: GroundTruthG, trials: int = 40) -> float:
    return sum(evaluate(plan, target, g, seed=s).success for s in range(trials)) / trials
