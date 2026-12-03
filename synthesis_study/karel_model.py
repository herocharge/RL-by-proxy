"""Predict only observable Karel sensors, reward and episode termination."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import random
import time

SENSORS = (
    "frontIsClear",
    "leftIsClear",
    "rightIsClear",
    "markersPresent",
    "noMarkersPresent",
)


def sensors(env):
    # Passive reads of the same five public sensors; don't consume native API calls.
    return sum(int(env.bool_features[name]()) << i for i, name in enumerate(SENSORS))


class Model:
    def __init__(self, history_length=2):
        if history_length < 1:
            raise ValueError("history_length must be positive")
        self.history_length = history_length
        self.tables = defaultdict(Counter)
        self.initial = {}

    def keys(self, history, obs, act):
        for length in range(min(self.history_length, len(history)), -1, -1):
            yield (history[-length:] if length else (), obs, act)

    def predict(self, history, obs, act):
        for key in self.keys(history, obs, act):
            if key in self.tables:
                return self.tables[key].most_common(1)[0][0]
        return None

    def train(self, start, obs, records):
        self.initial[start] = obs
        history = ()
        for before, action, after, reward, done in records:
            for k in self.keys(history, before, action):
                self.tables[k][after, reward, done] += 1
            history = (history + ((before, action),))[-self.history_length:]


@dataclass(frozen=True)
class Snapshot:
    obs: int
    history: tuple


class Imagined:
    def __init__(self, model, obs, max_steps):
        self.model = model
        self.obs = obs
        self.history = ()
        self.steps = 0
        self.queries = 0
        self.value = 0.0
        self.done = False
        self.max_steps = max_steps

    def __deepcopy__(self, memo):
        return Snapshot(self.obs, self.history)

    def __eq__(self, other):
        return (
            isinstance(other, Snapshot)
            and self.obs == other.obs
            and self.history == other.history
        )

    def crash(self):
        self.done = True

    def is_crashed(self):
        return self.done

    def get_bool_feature(self, name):
        self.queries += 1
        if self.queries > 10000:
            self.crash()
        return bool((self.obs >> SENSORS.index(name)) & 1)

    def run_action(self, name):
        result = self.model.predict(self.history, self.obs, name)
        self.steps += 1
        if result is None:
            self.crash()
            return
        self.history = (self.history + ((self.obs, name),))[-self.model.history_length:]
        self.obs, reward, self.done = result
        self.value += reward
        self.done = self.done or self.steps >= self.max_steps


class Ranker:
    def __init__(self, cfg, seed, mode, dsl, imagined_env=Imagined):
        self.model = Model()
        self.cfg = cfg
        self.mode = mode
        self.dsl = dsl
        self.imagined_env = imagined_env
        self.rng = random.Random(seed + 14009)
        self.used = 0.0
        self.rollouts = 0
        self.steps = 0
        self.batches = 0
        self.partial_candidates = 0
        self.real_programs = 0
        self.reordered_batches = 0

    def score(self, program):
        total = 0.0
        for obs in self.model.initial.values():
            env = self.imagined_env(self.model, obs, self.cfg["imagined_horizon"])
            for _ in program.run_generator(env):
                if env.done:
                    break
            self.rollouts += 1
            self.steps += env.steps
            total += env.value
        # WHILE keeps state snapshots on its node until the next execution.
        for n in program.get_all_nodes():
            n.reset_state()
        return total / len(self.model.initial)

    def rank(self, neighbors):
        from prog_policies.base.dsl_nodes import Action

        if (
            self.real_programs < self.cfg["min_executed_programs"]
            or self.used >= self.cfg["thinking_seconds"]
        ):
            return neighbors
        start = time.perf_counter()
        scores = []
        draws = []
        actions = list(self.dsl.action_probs)
        if self.mode == "model_partial":
            # Same suffix draws by hole index for every sibling in this neighborhood.
            draws = [
                self.rng.choices(
                    actions, weights=list(self.dsl.action_probs.values()), k=45
                )
                for _ in range(self.cfg["completions"])
            ]
        for p in neighbors:
            if self.used + time.perf_counter() - start >= self.cfg["thinking_seconds"]:
                self.used += time.perf_counter() - start
                return neighbors  # never reorder a partially scored neighborhood
            if self.mode == "model_complete":
                scores.append(self.score(p))
                continue
            leaves = [n for n in p.get_all_nodes() if isinstance(n, Action)]
            # Hold syntax and the first ceil(A/2) action bindings fixed. A
            # singleton is already complete, so score it once.
            holes = leaves[(len(leaves) + 1) // 2 :]
            if not holes:
                scores.append(self.score(p))
                continue
            self.partial_candidates += 1
            names = [n.name for n in holes]
            values = []
            try:
                for suffix in draws:
                    for n, a in zip(holes, suffix):
                        n.name = a
                    values.append(self.score(p))
            finally:
                for n, a in zip(holes, names):
                    n.name = a
            scores.append(sum(values) / len(values))
        self.batches += 1
        self.used += time.perf_counter() - start
        # Stable ties retain the published generator's proposal order.
        order = sorted(range(len(neighbors)), key=scores.__getitem__, reverse=True)
        self.reordered_batches += int(order != list(range(len(neighbors))))
        return [neighbors[i] for i in order]
