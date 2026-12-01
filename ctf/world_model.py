"""A small empirical rollout model learned only from policy-visible traces.

The model sees the current host (which Program.act also receives), the four
observation bits, chosen action, immediate reward, and termination. It never
reads access arrays, credentials, or simulator transition rules.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from .dsl import ACTIONS, SENSORS, Program


Observation = tuple[bool, bool, bool, bool]
Outcome = tuple[int, Observation | None, bool]


def observation(record: dict) -> Observation:
    return tuple(bool(record["observation"][name]) for name in SENSORS)


def role(host: int, num_hosts: int) -> int:
    return 0 if host == 0 else 2 if host == num_hosts - 1 else 1


@dataclass
class ImaginedTrace:
    steps: list[tuple[int, Observation, int, float]]
    furthest_host: int
    total_reward: float
    success: bool
    unknown_at_host: int | None
    fallback_steps: int

    @property
    def score(self) -> float:
        # Depth is the task objective. A reachable unseen transition is a
        # standard optimism bonus; return only breaks near ties.
        return (self.furthest_host + 2.0 * self.success
                + 0.75 * (self.unknown_at_host is not None)
                + 0.02 * self.total_reward - 0.05 * self.fallback_steps)


class TraceWorldModel:
    """Backoff empirical dynamics model with one-step observable predictions."""

    def __init__(self, num_hosts: int, max_steps: int):
        self.num_hosts = num_hosts
        self.max_steps = max_steps
        self.initial_observation: Observation | None = None
        self.counts: dict[tuple, Counter[Outcome]] = defaultdict(Counter)
        self.reward_sums: dict[tuple, dict[Outcome, float]] = defaultdict(dict)
        self.episodes = 0
        self.transitions = 0
        self.queries = 0

    def _keys(self, host, obs, action, previous):
        host_role = role(host, self.num_hosts)
        return (("history", host_role, obs, action, previous),
                ("role", host_role, obs, action),
                ("pooled", obs, action))

    def add_result(self, result):
        records = result.trace
        if not records:
            raise ValueError("a visible trace is required to train the model")
        if self.initial_observation is None:
            self.initial_observation = observation(records[0])
        previous = None
        seen_in_episode = set()
        for index, record in enumerate(records):
            obs = observation(record)
            action = ACTIONS.index(record["action"])
            host = int(record["state_before"]["host"])
            next_host = int(record["state_after"]["host"])
            done = record["termination_reason"] == "flag"
            if not done and index + 1 == len(records):
                break  # The step-limit trace has no next observation.
            next_obs = None if done else observation(records[index + 1])
            outcome: Outcome = (next_host - host, next_obs, done)
            reward = float(record["immediate_reward"])
            for key in self._keys(host, obs, action, previous):
                # Repeated no-op steps within one episode add no new evidence.
                pair = (key, outcome)
                if pair in seen_in_episode:
                    continue
                seen_in_episode.add(pair)
                self.counts[key][outcome] += 1
                rewards = self.reward_sums[key]
                rewards[outcome] = rewards.get(outcome, 0.0) + reward
                self.transitions += 1
            previous = (obs, action)
        self.episodes += 1

    def predict(self, host, obs, action, previous):
        for level, key in enumerate(self._keys(host, obs, action, previous)):
            counts = self.counts.get(key)
            if counts:
                outcome = max(counts.items(), key=lambda item: (item[1], item[0][0]))[0]
                reward = self.reward_sums[key][outcome] / counts[outcome]
                return outcome, reward, level
        return None

    def rollout(self, program: Program) -> ImaginedTrace:
        self.queries += 1
        if self.initial_observation is None:
            return ImaginedTrace([], 0, 0.0, False, 0, 0)
        host = 0
        obs = self.initial_observation
        previous = None
        steps = []
        total_reward = 0.0
        furthest = 0
        fallback_steps = 0
        for _ in range(self.max_steps):
            action, _ = program.act(obs, host)
            prediction = self.predict(host, obs, action, previous)
            if prediction is None:
                return ImaginedTrace(steps, furthest, total_reward, False, host, fallback_steps)
            (delta, next_obs, done), reward, backoff_level = prediction
            fallback_steps += backoff_level > 0
            steps.append((host, obs, action, reward))
            total_reward += reward
            previous = (obs, action)
            host = max(0, min(self.num_hosts - 1, host + delta))
            furthest = max(furthest, host)
            if done:
                return ImaginedTrace(steps, furthest, total_reward, True, None, fallback_steps)
            if next_obs is None:
                return ImaginedTrace(steps, furthest, total_reward, False, host, fallback_steps)
            obs = next_obs
        return ImaginedTrace(steps, furthest, total_reward, False, None, fallback_steps)
