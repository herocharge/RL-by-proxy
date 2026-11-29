"""Deterministic three-host CTF network and shared playbook evaluator.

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

from ctf_dsl import Program, ACTIONS

# --- Fixed network -----------------------------------------------------------
# Host 0: web host, reachable from outside, exploitable, leaks cred for host 1.
# Host 1: internal host, reached with cred_1; root here leaks cred for host 2.
# Host 2: target host, reached with cred_2; root here captures the flag.
NUM_HOSTS = 3
CRED_FOR = {1: "cred_1", 2: "cred_2"}      # credential each host requires to enter
LOOT_USER = {0: "cred_1"}                   # cred harvested on first USER shell
LOOT_ROOT = {1: "cred_2"}                   # cred harvested on first ROOT shell
MAX_STEPS = 100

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


def _usable_cred_host(access, creds):
    """Lowest-index un-entered host whose required credential is held, else None."""
    for h in range(NUM_HOSTS):
        if access[h] == 0 and CRED_FOR.get(h) in creds:
            return h
    return None


def _observe(cur, access, scanned, creds):
    return (scanned[cur], access[cur] >= 1, access[cur] == 2, _usable_cred_host(access, creds) is not None)


def evaluate(program: Program, trace: bool = False, max_steps: int = MAX_STEPS) -> Result:
    cur = 0
    access = [0, 0, 0]          # 0=none, 1=user shell, 2=root
    scanned = [False, False, False]
    creds: set[str] = set()
    reached = {0}               # host 0 is reachable from the start
    milestones = {"foothold0": False, "root0": False, "lateral1": False}
    records: list[dict] = []
    counts = [0] * 5
    total = 0.0

    def harvest(h, level):
        loot = (LOOT_USER if level == 1 else LOOT_ROOT).get(h)
        if loot:
            creds.add(loot)

    for t in range(max_steps):
        obs = _observe(cur, access, scanned, creds)
        action, fired = program.act(obs)
        counts[fired] += 1
        before = {"host": cur, "access": list(access), "creds": sorted(creds)} if trace else None

        if action == 0:  # scan
            scanned[cur] = True
        elif action == 1:  # exploit -> user shell (needs recon, no shell yet)
            if scanned[cur] and access[cur] == 0:
                access[cur] = 1
                reached.add(cur)
                harvest(cur, 1)
        elif action == 2:  # use_cred -> land a user shell on a new reachable host
            h = _usable_cred_host(access, creds)
            if h is not None:
                cur = h
                access[h] = 1
                reached.add(h)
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
        success = access[2] == 2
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
            return Result(round(total, 12), True, t + 1, records, counts)
    return Result(round(total, 12), False, max_steps, records, counts)


# Feasibility reference (the intended winning playbook); never given to optimizers.
# scan, exploit, then escalate-before-pivot so it also roots host 0 for the decoy
# checkpoint: not_scanned->scan, not_shell->exploit, not_root->escalate,
# have_usable_cred->use_cred. Reaches all three checkpoints and the flag.
REFERENCE = Program((4, 0, 5, 1, 6, 3, 3, 2, 0))
