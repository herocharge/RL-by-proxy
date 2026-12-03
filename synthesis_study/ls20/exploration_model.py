"""Online prediction and imagined execution using only the program's public sensors."""

from collections import Counter, defaultdict
from itertools import combinations
import random

from ..karel_model import Model
from .environment import ImaginedScreen


class Ensemble:
    def __init__(self, seed, size=5, history_length=2):
        if size < 2:
            raise ValueError("Disagreement requires at least two predictors")
        self.history_length = history_length
        self.members = [Model(history_length) for _ in range(size)]
        self.action_counts = [defaultdict(Counter) for _ in self.members]
        self.random = random.Random(seed)
        self.extra_random = random.Random(seed + 17011)
        self.cache = {}

    def predict(self, history, obs, action, member_index=None):
        key = (history, obs, action)
        if key not in self.cache:
            self.cache[key] = self._votes(history, obs, action)
        consensus, disagreement, votes = self.cache[key]
        prediction = consensus if member_index is None else votes[member_index]
        return prediction, disagreement

    def _votes(self, history, obs, action):
        votes = []
        for member, counts in zip(self.members, self.action_counts, strict=True):
            result = member.predict(history, obs, action)
            if result is None:
                fallback = counts.get(action)
                result = (
                    fallback.most_common(1)[0][0] if fallback else (obs, 0.0, False)
                )
            votes.append(result)
        consensus = Counter(votes).most_common(1)[0][0]
        differences = sum((a[0] ^ b[0]).bit_count() for a, b in combinations(votes, 2))
        disagreement = differences / (16 * len(votes) * (len(votes) - 1) / 2)
        return consensus, disagreement, votes

    def learn(self, trace, *, replay_rng=None):
        # Keep the original five members' bootstrap samples identical when widening.
        for i, (member, counts) in enumerate(
            zip(self.members, self.action_counts, strict=True)
        ):
            rng = (
                replay_rng
                if replay_rng is not None
                else (self.random if i < 5 else self.extra_random)
            )
            if rng.random() < 0.8:
                member.train(0, 0, trace)
                for _, action, after, reward, done in trace:
                    counts[action][after, reward, done] += 1
        self.cache.clear()


class Rollout(ImaginedScreen):
    def __init__(self, ensemble, horizon, member_index=None):
        super().__init__(ensemble, 0, horizon)
        self.member_index = member_index
        self.seen = set()
        self.bonus = 0.0

    def run_action(self, action):
        key = (self.history, self.obs, action)
        (after, reward, done), disagreement = self.model.predict(
            *key, self.member_index
        )
        if key not in self.seen:
            self.bonus += 0.97**self.steps * disagreement
            self.seen.add(key)
        self.history = (self.history + ((self.obs, action),))[
            -self.model.history_length :
        ]
        self.steps += 1
        self.obs = after
        self.value += reward
        self.done = done or self.steps >= self.max_steps


def imagine_components(program, ensemble, horizon, member_index=None):
    env = Rollout(ensemble, horizon, member_index)
    for _ in program.run_generator(env):
        if env.done:
            break
    for node in program.get_all_nodes():
        node.reset_state()
    return env.bonus + env.value, env.steps, env.value


def imagine(program, ensemble, horizon, member_index=None):
    score, length, _ = imagine_components(program, ensemble, horizon, member_index)
    return score, length
