"""A deterministic, partially observed investigation across dependent hosts.

Each level has a hub and two branches. One branch supplies a key needed to
enter the other; both artifacts open the route to the next level. Every real
evaluation resets the instance. Traces expose only the policy observation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import random

from .dsl import Observation, Program


@dataclass(frozen=True)
class Scenario:
    levels: int = 2
    instance_seed: int = 0
    reward_mode: str = "milestones"

    def __post_init__(self):
        if self.levels < 1:
            raise ValueError("levels must be positive")
        if self.reward_mode not in ("terminal", "milestones"):
            raise ValueError("reward_mode must be terminal or milestones")

    @property
    def num_hosts(self) -> int:
        return 3 * self.levels + 1

    @property
    def max_steps(self) -> int:
        return 32 * self.levels + 8


@dataclass(frozen=True)
class _BranchProfile:
    service: int
    config: int
    local_a: int
    local_b: int
    stash: bool


@dataclass(frozen=True)
class _LevelProfile:
    hub_a: int
    hub_b: int
    source_side: int
    branches: tuple[_BranchProfile, _BranchProfile]


@dataclass(frozen=True)
class _Instance:
    entry_methods: tuple[int, ...]       # indexed by 3*service + config
    prepare_options: tuple[int, ...]     # indexed by 3*local_a + local_b
    escalation_methods: tuple[int, ...]  # indexed by 3*local_a + local_b
    source_sides: tuple[int, ...]        # indexed by 2*hub_a + hub_b
    levels: tuple[_LevelProfile, ...]


def _instance(scenario: Scenario) -> _Instance:
    rng = random.Random(scenario.instance_seed)
    entry = [0, 1, 2] * 3
    escalation = [0, 1, 2] * 3
    preparation = [0, 1, 0, 1, 0, 1, 0, 1, rng.randrange(2)]
    source = [0, 0, 1, 1]
    for values in (entry, escalation, preparation, source):
        rng.shuffle(values)
    clue_pairs = []
    while len(clue_pairs) < scenario.levels:
        block = [(a, b) for a in range(2) for b in range(2)]
        rng.shuffle(block)
        clue_pairs.extend(block)
    profiles = []
    for index in range(scenario.levels):
        hub_a, hub_b = clue_pairs[index]
        source_side = source[2 * hub_a + hub_b]
        stash_side = rng.randrange(2)
        branches = tuple(_BranchProfile(
            service=rng.randrange(3), config=rng.randrange(3),
            local_a=rng.randrange(3), local_b=rng.randrange(3),
            stash=side == stash_side,
        ) for side in range(2))
        profiles.append(_LevelProfile(hub_a, hub_b, source_side, branches))
    return _Instance(tuple(entry), tuple(preparation), tuple(escalation),
                     tuple(source), tuple(profiles))


@dataclass
class Result:
    reward: float
    success: bool
    steps: int
    trace: list[dict]
    completed_levels: int
    artifacts_collected: int
    furthest_level: int


def evaluate(program: Program, *, scenario: Scenario = Scenario(),
             trace: bool = False, max_steps: int | None = None) -> Result:
    """Run a policy on one fresh copy of the deterministic instance."""
    hidden = _instance(scenario)
    levels = scenario.levels
    limit = scenario.max_steps if max_steps is None else max_steps
    if limit < 1:
        raise ValueError("max_steps must be positive")
    level = 0
    location = "hub"
    hub_a_seen = [False] * levels
    hub_b_seen = [False] * levels
    artifacts = [[False, False] for _ in range(levels)]
    keys = [False] * levels
    gates = [False] * levels
    service_seen = [False] * (2 * levels)
    config_seen = [False] * (2 * levels)
    local_seen = [False] * (2 * levels)
    access = [0] * (2 * levels)
    prepared: list[int | None] = [None] * (2 * levels)
    feedback = "start"
    records: list[dict] = []
    total_reward = 0.0
    furthest_level = 0

    def observe() -> Observation:
        if location == "goal":
            return Observation(host=3 * levels, level=levels, levels=levels,
                               location="goal", last_feedback=feedback)
        profile = hidden.levels[level]
        side = 0 if location == "left" else 1 if location == "right" else None
        branch = profile.branches[side] if side is not None else None
        slot = 2 * level + side if side is not None else None
        return Observation(
            host=3 * level + (side + 1 if side is not None else 0),
            level=level, levels=levels, location=location,
            hub_a=profile.hub_a if hub_a_seen[level] else None,
            hub_b=profile.hub_b if hub_b_seen[level] else None,
            left_done=artifacts[level][0], right_done=artifacts[level][1],
            branch_done=artifacts[level][side] if side is not None else False,
            key_ready=keys[level], gate_open=gates[level],
            service=branch.service if side is not None and service_seen[slot] else None,
            config=branch.config if side is not None and config_seen[slot] else None,
            access=access[slot] if side is not None else 0,
            local_a=branch.local_a if side is not None and local_seen[slot] else None,
            local_b=branch.local_b if side is not None and local_seen[slot] else None,
            stash=branch.stash if side is not None and local_seen[slot] else None,
            prepared=prepared[slot] if side is not None else None,
            last_feedback=feedback,
        )

    for step in range(limit):
        before = observe()
        action, fired = program.act(before)
        verb, option = action.verb, action.option
        side = 0 if location == "left" else 1 if location == "right" else None
        slot = 2 * level + side if side is not None else None
        profile = hidden.levels[level] if location != "goal" else None
        branch = profile.branches[side] if side is not None else None
        feedback = "no_progress"
        bonus = 0.0
        success = False

        if location == "goal" and verb == "collect":
            feedback = "flag_captured"
            success = True
        elif location == "hub":
            if verb == "probe_hub_a" and not hub_a_seen[level]:
                hub_a_seen[level] = True
                feedback, bonus = "evidence_found", 0.02
            elif verb == "probe_hub_b" and not hub_b_seen[level]:
                hub_b_seen[level] = True
                feedback, bonus = "evidence_found", 0.02
            elif verb == "move_left":
                location = "left"
                feedback = "moved"
            elif verb == "move_right":
                location = "right"
                feedback = "moved"
            elif verb == "open_gate" and all(artifacts[level]) and not gates[level]:
                gates[level] = True
                feedback, bonus = "gate_opened", 0.20
            elif verb == "move_forward" and gates[level]:
                level += 1
                furthest_level = max(furthest_level, level)
                location = "goal" if level == levels else "hub"
                feedback, bonus = "moved", 0.05
        elif side is not None:
            if verb == "move_back":
                location = "hub"
                feedback = "moved"
            elif verb == "scan" and not service_seen[slot]:
                service_seen[slot] = True
                feedback, bonus = "evidence_found", 0.02
            elif verb == "inspect_config" and service_seen[slot] and not config_seen[slot]:
                config_seen[slot] = True
                feedback, bonus = "evidence_found", 0.02
            elif (verb == "enter" and config_seen[slot] and access[slot] == 0
                  and (side == profile.source_side or keys[level])
                  and option == hidden.entry_methods[3 * branch.service + branch.config]):
                access[slot] = 1
                feedback, bonus = "access_granted", 0.10
            elif verb == "inspect_local" and access[slot] >= 1 and not local_seen[slot]:
                local_seen[slot] = True
                feedback, bonus = "evidence_found", 0.02
            elif (verb == "prepare" and access[slot] >= 1 and local_seen[slot]
                  and prepared[slot] is None):
                # Either preparation looks plausible; only later escalation
                # reveals whether its interaction with the method works.
                prepared[slot] = option
                feedback = "prepared"
            elif (verb == "escalate" and access[slot] == 1 and local_seen[slot]
                  and prepared[slot] == hidden.prepare_options[
                      3 * branch.local_a + branch.local_b]
                  and option == hidden.escalation_methods[
                      3 * branch.local_a + branch.local_b]):
                access[slot] = 2
                feedback, bonus = "privileged", 0.10
            elif (verb == "collect" and not artifacts[level][side]
                  and (access[slot] == 2 or
                       (access[slot] == 1 and local_seen[slot] and branch.stash))):
                artifacts[level][side] = True
                if side == profile.source_side:
                    keys[level] = True
                feedback, bonus = "artifact_collected", 0.15

        reward = -0.002 + (bonus if scenario.reward_mode == "milestones" else 0.0)
        if success:
            reward += 2.0
        total_reward += reward
        if trace:
            records.append({
                "timestep": step, "observation": asdict(before),
                "action": {"verb": verb, "option": option},
                "rule_fired": fired, "feedback": feedback,
                "next_observation": asdict(observe()),
                "immediate_reward": round(reward, 6),
                "termination_reason": "flag" if success else
                                      ("step_limit" if step == limit - 1 else None),
            })
        if success:
            return Result(round(total_reward, 12), True, step + 1, records,
                          sum(gates), sum(sum(pair) for pair in artifacts),
                          furthest_level)
    return Result(round(total_reward, 12), False, limit, records,
                  sum(gates), sum(sum(pair) for pair in artifacts),
                  furthest_level)
