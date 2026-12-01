"""Deterministic evidence, access, and route dependencies for program search.

Each evaluation resets the same instance. Traces contain policy-visible facts,
actions, feedback, and rewards; host profiles and access arrays stay internal.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import random

from .dsl import Observation, Program


@dataclass(frozen=True)
class Scenario:
    num_hosts: int = 6
    instance_seed: int = 0
    reward_mode: str = "milestones"

    def __post_init__(self):
        if self.num_hosts < 3:
            raise ValueError("the evidence chain needs at least three hosts")
        if self.reward_mode not in ("terminal", "milestones"):
            raise ValueError("reward_mode must be terminal or milestones")

    @property
    def max_steps(self) -> int:
        return max(40, 8 * self.num_hosts)


@dataclass(frozen=True)
class _HostProfile:
    service: int
    config: int
    local_method: int
    user_leak: bool

    @property
    def entry_method(self) -> int:
        # Neither public clue alone identifies the entry method.
        return (self.service + self.config) % 3


def _profiles(scenario: Scenario) -> tuple[_HostProfile, ...]:
    rng = random.Random(scenario.instance_seed)
    pairs = [(service, config) for service in range(3) for config in range(3)]
    public = []
    while len(public) < scenario.num_hosts:
        block = pairs.copy()
        rng.shuffle(block)
        public.extend(block)
    leak_positions = set()
    for start in range(0, scenario.num_hosts - 1, 3):
        candidates = list(range(start, min(start + 3, scenario.num_hosts - 1)))
        leak_positions.add(rng.choice(candidates))
    local_methods = []
    while len(local_methods) < scenario.num_hosts:
        block = list(range(3))
        rng.shuffle(block)
        local_methods.extend(block)
    return tuple(_HostProfile(service, config, local_methods[index],
                              index in leak_positions)
                 for index, (service, config) in enumerate(public[:scenario.num_hosts]))


@dataclass
class Result:
    reward: float
    success: bool
    steps: int
    trace: list[dict]
    furthest_host: int


def evaluate(program: Program, *, scenario: Scenario = Scenario(),
             trace: bool = False, max_steps: int | None = None) -> Result:
    """Run one program from a fresh reset; no state survives another call."""
    profiles = _profiles(scenario)
    count = scenario.num_hosts
    if max_steps is None:
        max_steps = scenario.max_steps
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    host = 0
    service_seen = [False] * count
    config_seen = [False] * count
    local_seen = [False] * count
    access = [0] * count
    route_ready = [False] * count
    feedback = "start"
    records: list[dict] = []
    total_reward = 0.0
    furthest_host = 0

    def observe() -> Observation:
        profile = profiles[host]
        return Observation(
            host=host, num_hosts=count,
            service=profile.service if service_seen[host] else None,
            config=profile.config if config_seen[host] else None,
            access=access[host],
            local_method=profile.local_method if local_seen[host] else None,
            user_leak=profile.user_leak if local_seen[host] else None,
            route_ready=route_ready[host], last_feedback=feedback,
        )

    for step in range(max_steps):
        before = observe()
        action, fired = program.act(before)
        profile = profiles[host]
        bonus = 0.0
        success = False
        if action.verb == "scan":
            if service_seen[host]:
                feedback = "already_scanned"
            else:
                service_seen[host] = True
                feedback = "service_found"
                bonus = 0.03
        elif action.verb == "inspect_config":
            if not service_seen[host]:
                feedback = "need_scan"
            elif config_seen[host]:
                feedback = "config_already_known"
            else:
                config_seen[host] = True
                feedback = "config_found"
                bonus = 0.03
        elif action.verb == "enter":
            if not config_seen[host]:
                feedback = "need_public_evidence"
            elif access[host] >= 1:
                feedback = "already_inside"
            elif action.method == profile.entry_method:
                access[host] = 1
                feedback = "foothold"
                bonus = 0.12
            else:
                feedback = "wrong_entry"
        elif action.verb == "inspect_local":
            if access[host] < 1:
                feedback = "need_user_access"
            elif local_seen[host]:
                feedback = "local_already_known"
            else:
                local_seen[host] = True
                feedback = "local_evidence_found"
                bonus = 0.03
        elif action.verb == "escalate":
            if access[host] < 1:
                feedback = "need_user_access"
            elif not local_seen[host]:
                feedback = "need_local_evidence"
            elif access[host] == 2:
                feedback = "already_root"
            elif action.method == profile.local_method:
                access[host] = 2
                feedback = "root_access"
                bonus = 0.12
            else:
                feedback = "wrong_escalation"
        elif action.verb == "collect":
            if host == count - 1:
                if access[host] == 2:
                    success = True
                    feedback = "flag_captured"
                else:
                    feedback = "need_root"
            elif route_ready[host]:
                feedback = "route_already_collected"
            elif access[host] == 2 or (access[host] == 1 and local_seen[host]
                                      and profile.user_leak):
                route_ready[host] = True
                feedback = "route_collected"
                bonus = 0.12
            else:
                feedback = "need_root_or_user_leak"
        elif action.verb == "pivot":
            if host == count - 1:
                feedback = "already_final"
            elif not route_ready[host]:
                feedback = "need_route"
            else:
                host += 1
                furthest_host = max(furthest_host, host)
                feedback = "moved"
                bonus = 0.05
        else:
            raise ValueError(f"unknown action: {action}")

        reward = -0.002 + (bonus if scenario.reward_mode == "milestones" else 0.0)
        if success:
            reward += 2.0
        total_reward += reward
        if trace:
            records.append({
                "timestep": step, "observation": asdict(before),
                "action": {"verb": action.verb, "method": action.method},
                "rule_fired": fired, "feedback": feedback,
                "next_observation": asdict(observe()),
                "immediate_reward": round(reward, 6),
                "termination_reason": "flag" if success else
                                      ("step_limit" if step == max_steps - 1 else None),
            })
        if success:
            return Result(round(total_reward, 12), True, step + 1, records, furthest_host)
    return Result(round(total_reward, 12), False, max_steps, records, furthest_host)
