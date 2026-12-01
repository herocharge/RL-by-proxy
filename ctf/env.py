"""Deterministic CTF chain with a three-host compatibility instance.

The simulator models a boot-to-root objective: starting as an unprivileged
outsider with only the web host reachable, the constructed playbook must chain
recon -> initial access -> lateral movement -> privilege escalation to obtain
root on the deepest host and read its flag. Each action abstracts a real tool
(scan=nmap, exploit=Metasploit/searchsploit, use_cred=ssh/hydra, escalate=
linpeas+local exploit); the simulator models each tool's outcome as a
precondition -> effect rule, exactly as an attack graph would.

Interface mirrors environment.py (same Result, same evaluate signature) so the
baselines port with no changes.
"""
from __future__ import annotations

from dataclasses import dataclass

from .dsl import Program, ACTIONS

# --- Fixed network -----------------------------------------------------------
# Host 0: web host, reachable from outside, exploitable, leaks cred for host 1.
# Host 1: internal host, reached with cred_1; root here leaks cred for host 2.
# Host 2: target host, reached with cred_2; root here captures the flag.
NUM_HOSTS = 3
CRED_FOR = {1: "cred_1", 2: "cred_2"}      # credential each host requires to enter
LOOT_USER = {0: "cred_1"}                   # cred harvested on first USER shell
LOOT_ROOT = {1: "cred_2"}                   # cred harvested on first ROOT shell
MAX_STEPS = 100


@dataclass(frozen=True)
class ChainSpec:
    """A deterministic chain; every interior root yields the next credential."""

    num_hosts: int = NUM_HOSTS
    deep_reward_mode: str = "none"
    deep_reward_total: float = 0.4

    def __post_init__(self):
        if self.num_hosts < 3:
            raise ValueError("CTF chains need at least three hosts")
        if self.deep_reward_mode not in ("none", "late", "periodic", "dense"):
            raise ValueError("unknown deep reward mode")
        if self.deep_reward_total < 0:
            raise ValueError("deep reward total must be nonnegative")

    @property
    def deep_checkpoints(self) -> tuple[int, ...]:
        """Deeper user-shell milestones; final-host root has its own goal reward."""
        last = self.num_hosts - 2
        if last < 2 or self.deep_reward_mode == "none":
            return ()
        if self.deep_reward_mode == "late":
            return (last,)
        if self.deep_reward_mode == "dense":
            return tuple(range(2, last + 1))
        return tuple(sorted(set(range(2, last + 1, 3)) | {last}))

    @property
    def max_steps(self) -> int:
        # The shortest complete route needs roughly two actions per host.
        return max(MAX_STEPS, 4 * self.num_hosts)


DEFAULT_SPEC = ChainSpec()

# Shaping milestones (first time each becomes true). Three checkpoints + goal,
# mirroring the maze. One checkpoint (root on host 0) is a deliberate OFF-PATH
# decoy: rooting the web host yields points but unlocks nothing toward the flag
# (only a USER shell on host 0 is needed, to harvest its credential). Playbooks
# that escalate the first host and loop collect easy points and never finish,
# reproducing the maze's checkpoint plateau with real exploit semantics.
CHECKPOINT_REWARD = 0.2
GOAL_REWARD = 1.0
STEP_PENALTY = -0.002


@dataclass
class Result:
    reward: float
    success: bool
    steps: int
    trace: list[dict]
    activation_counts: list[int]
    furthest_host: int = 0


def _usable_cred_host(access, creds):
    """Lowest-index un-entered host whose required credential is held, else None."""
    for h in range(1, len(access)):
        if access[h] == 0 and f"cred_{h}" in creds:
            return h
    return None


def _observe(cur, access, scanned, creds):
    return (scanned[cur], access[cur] >= 1, access[cur] == 2, _usable_cred_host(access, creds) is not None)


def evaluate(program: Program, trace: bool = False, max_steps: int | None = None,
             *, spec: ChainSpec = DEFAULT_SPEC) -> Result:
    if max_steps is None:
        max_steps = spec.max_steps
    cur = 0
    access = [0] * spec.num_hosts          # 0=none, 1=user shell, 2=root
    scanned = [False] * spec.num_hosts
    creds: set[str] = set()
    milestones = {"foothold0": False, "root0": False, "lateral1": False}
    deep_checkpoints = spec.deep_checkpoints
    deep_bonus = spec.deep_reward_total / len(deep_checkpoints) if deep_checkpoints else 0.0
    deep_reached: set[int] = set()
    records: list[dict] = []
    counts = [0] * 5
    total = 0.0

    def harvest(h, level):
        if h == 0 and level == 1:
            creds.add("cred_1")
        elif 1 <= h < spec.num_hosts - 1 and level == 2:
            creds.add(f"cred_{h+1}")

    for t in range(max_steps):
        obs = _observe(cur, access, scanned, creds)
        action, fired = program.act(obs, cur)
        counts[fired] += 1
        before = {"host": cur, "access": list(access), "creds": sorted(creds)} if trace else None

        if action == 0:  # scan
            scanned[cur] = True
        elif action == 1:  # exploit -> user shell (needs recon, no shell yet)
            if scanned[cur] and access[cur] == 0:
                access[cur] = 1
                harvest(cur, 1)
        elif action == 2:  # use_cred -> land a user shell on a new reachable host
            h = _usable_cred_host(access, creds)
            if h is not None:
                cur = h
                access[h] = 1
                harvest(h, 1)
        elif action == 3:  # escalate -> root (needs an existing user shell)
            if access[cur] == 1:
                access[cur] = 2
                harvest(cur, 2)

        reward = STEP_PENALTY
        new_events = []
        for name, cond in (("foothold0", access[0] >= 1), ("root0", access[0] == 2), ("lateral1", access[1] >= 1)):
            if cond and not milestones[name]:
                milestones[name] = True
                reward += CHECKPOINT_REWARD
                new_events.append(name)
        for h in deep_checkpoints:
            if access[h] >= 1 and h not in deep_reached:
                deep_reached.add(h)
                reward += deep_bonus
                new_events.append(f"deep{h}")
        success = access[-1] == 2
        if success:
            reward += GOAL_REWARD
        total += reward

        if trace:
            records.append({"program_id": program.id, "timestep": t, "state_before": before,
                            "observation": dict(zip(("scanned_here", "shell_here", "root_here", "have_usable_cred"), obs)),
                            "rule_fired": fired + 1 if fired < 4 else "default",
                            "action": ACTIONS[action], "immediate_reward": round(reward, 6),
                            "state_after": {"host": cur, "access": list(access), "creds": sorted(creds)},
                            "milestones_reached": new_events,
                            "termination_reason": "flag" if success else ("step_limit" if t == max_steps - 1 else None)})
        if success:
            return Result(round(total, 12), True, t + 1, records, counts,
                          max(h for h, level in enumerate(access) if level >= 1))
    return Result(round(total, 12), False, max_steps, records, counts,
                  max((h for h, level in enumerate(access) if level >= 1), default=0))


def __getattr__(name):
    """Keep the old reference import working without exposing it to search."""
    if name == "REFERENCE":
        from .validation import REFERENCE
        return REFERENCE
    raise AttributeError(name)
