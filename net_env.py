"""Distribution of service-typed networks with stochastic, detectable exploitation.

A Target is a linear chain of N hosts, each running one of NUM_SERVICES services,
plus a hidden permutation sigma mapping each service to the exploit that CAN work
on it on this target (patch levels differ across targets). Boot-to-root: for each
host, scan it, land the sigma-correct exploit, advance (a shell grants reachability
to the next host), and root the final host for the flag.

Exploitation is stochastic and noisy, so knowing the right exploit is NECESSARY
but not SUFFICIENT:
  * the sigma-correct exploit succeeds only with probability `reliability`; a
    failed attempt is noisy and can be retried;
  * the wrong exploit never works and is very noisy;
  * every noisy action accumulates detection; crossing the target's `defense`
    threshold gets you caught and ends the run.
Therefore a single real execution is noisy (you may need several to tell whether
a playbook works on a target), which is what makes the real-execution budget and
outcome prediction meaningful. recon() reveals sigma PARTIALLY -- what the
amortized constructor conditions on.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from net_dsl import Program, ACTIONS, NUM_RULES, NUM_SERVICES

MAX_STEPS = 100
STEP_PENALTY = -0.002
FOOTHOLD_REWARD = 0.1
DECOY_REWARD = 0.2
GOAL_REWARD = 1.0
CAUGHT_PENALTY = -0.5

NOISE_SCAN = 0.05          # recon is a little noisy
NOISE_FAIL = 0.25          # a correct exploit that misfired: loud, so retries are risky
NOISE_WRONG = 0.6          # wrong exploit: very loud
RELIABILITY_CHOICES = (0.5, 0.75, 1.0)
DEFENSE_CHOICES = (0.5, 0.9, 1.6)   # detection budget before you are caught


@dataclass(frozen=True)
class Target:
    services: tuple[int, ...]   # service id per host
    sigma: tuple[int, ...]      # sigma[service] = exploit id that CAN work here
    reliability: float          # success prob of the correct exploit per attempt
    defense: float              # detection budget; exceed it and you are caught

    @property
    def num_hosts(self):
        return len(self.services)

    @property
    def id(self):
        return (f"svc{''.join(map(str, self.services))}_sig{''.join(map(str, self.sigma))}"
                f"_r{int(self.reliability*10)}_d{int(self.defense*10)}")


@dataclass(frozen=True)
class Recon:
    sigma_known: tuple[int, ...]   # per service: the exploit id, or -1 if unknown
    num_hosts: int


@dataclass
class Result:
    reward: float
    success: bool
    steps: int
    trace: list[dict]
    activation_counts: list[int]


def random_target(rng, min_hosts=3, max_hosts=3, num_services=NUM_SERVICES) -> Target:
    n = rng.randint(min_hosts, max_hosts)
    services = tuple(rng.randrange(num_services) for _ in range(n))
    sigma = list(range(num_services)); rng.shuffle(sigma)
    return Target(services, tuple(sigma), rng.choice(RELIABILITY_CHOICES), rng.choice(DEFENSE_CHOICES))


def recon(target: Target, coverage: float = 1.0, seed: int = 0) -> Recon:
    rng = random.Random((hash(target.id) ^ (seed * 2654435761)) & 0xFFFFFFFF)
    known = tuple(target.sigma[s] if rng.random() < coverage else -1 for s in range(len(target.sigma)))
    return Recon(known, target.num_hosts)


def _frontier_open(reachable, access, cur, n):
    return any(i != cur and reachable[i] and access[i] == 0 for i in range(n))


def _advance_target(reachable, access, cur, n):
    for i in range(n):
        if i != cur and reachable[i] and access[i] == 0:
            return i
    return None


def _observe(cur, access, scanned, reachable, target):
    n = target.num_hosts
    svc = target.services[cur] if scanned[cur] else None
    return (scanned[cur], access[cur] >= 1, access[cur] == 2,
            _frontier_open(reachable, access, cur, n),
            svc == 0, svc == 1, svc == 2)


def evaluate(program: Program, target: Target, trace: bool = False,
             max_steps: int = MAX_STEPS, seed: int = 0) -> Result:
    rng = random.Random(seed)
    n = target.num_hosts
    cur = 0
    access = [0] * n
    scanned = [False] * n
    reachable = [False] * n
    reachable[0] = True
    footholds = [False] * n
    decoyed = [False] * n
    noise = 0.0
    records: list[dict] = []
    counts = [0] * (NUM_RULES + 1)
    total = 0.0

    for t in range(max_steps):
        obs = _observe(cur, access, scanned, reachable, target)
        action, fired = program.act(obs)
        counts[fired] += 1
        before = {"host": cur, "access": list(access)} if trace else None
        reward = STEP_PENALTY
        events = []

        if action == 0:  # scan
            scanned[cur] = True
            noise += NOISE_SCAN
        elif 1 <= action <= 3:  # exploit_k: stochastic, noisy
            k = action - 1
            if reachable[cur] and scanned[cur] and access[cur] == 0:
                if k == target.sigma[target.services[cur]]:
                    if rng.random() < target.reliability:
                        access[cur] = 1
                        if cur + 1 < n:
                            reachable[cur + 1] = True
                    else:
                        noise += NOISE_FAIL           # correct exploit misfired; retry possible
                else:
                    noise += NOISE_WRONG              # wrong exploit; loud
        elif action == 4:  # advance
            nxt = _advance_target(reachable, access, cur, n)
            if nxt is not None:
                cur = nxt
        elif action == 5:  # escalate
            if access[cur] == 1:
                access[cur] = 2

        caught = noise >= target.defense
        if not caught:
            if access[cur] >= 1 and not footholds[cur]:
                footholds[cur] = True; reward += FOOTHOLD_REWARD; events.append(f"foothold{cur}")
            if access[cur] == 2 and cur != n - 1 and not decoyed[cur]:
                decoyed[cur] = True; reward += DECOY_REWARD; events.append(f"decoy_root{cur}")
        else:
            reward += CAUGHT_PENALTY
        success = access[n - 1] == 2
        if success:
            reward += GOAL_REWARD
        total += reward

        if trace:
            records.append({"program_id": program.id, "timestep": t, "state_before": before,
                            "observation": dict(zip(("scanned_here", "shell_here", "root_here", "frontier_open",
                                                     "svc_is_0", "svc_is_1", "svc_is_2"), obs)),
                            "rule_fired": fired + 1 if fired < NUM_RULES else "default",
                            "action": ACTIONS[action], "immediate_reward": round(reward, 6),
                            "noise": round(noise, 4),
                            "state_after": {"host": cur, "access": list(access)},
                            "milestones_reached": events, "caught": caught,
                            "termination_reason": ("flag" if success else "caught" if caught
                                                   else "step_limit" if t == max_steps - 1 else None)})
        if success or caught:
            return Result(round(total, 12), success, t + 1, records, counts)
    return Result(round(total, 12), False, max_steps, records, counts)


def success_rate(program: Program, target: Target, trials: int = 20) -> float:
    """Monte-Carlo success probability of a playbook on a target (stochastic env)."""
    return sum(evaluate(program, target, seed=s).success for s in range(trials)) / trials


def oracle_program(target: Target) -> Program:
    return _program_for_sigma(target.sigma)


def oracle_from_recon(recon_ctx: Recon, fallback=0) -> Program:
    sigma = tuple(e if e >= 0 else fallback for e in recon_ctx.sigma_known)
    return _program_for_sigma(sigma)


def _program_for_sigma(sigma) -> Program:
    # R1 frontier_open->advance, R2 shell_here->escalate, R3 not_scanned->scan,
    # R4-6 svc_is_k -> exploit_{sigma[k]}, default scan.  (exploit_j action id = 1+j)
    return Program((3, 4, 1, 5, 7, 0,
                    4, 1 + sigma[0], 5, 1 + sigma[1], 6, 1 + sigma[2], 0))
