"""Direct search over the same bounded language used by model planners."""

import math
import random
import numpy as np

from .game import LIMIT, TOKENS

BASELINES = ("random", "distinct", "hill", "sideways", "cache_hill", "cem", "reinforce")


def random_program(rng):
    return tuple(rng.choices(range(TOKENS), k=LIMIT))


def mutate(program, rng):
    i = rng.randrange(LIMIT)
    return (
        program[:i]
        + ((program[i] + rng.randrange(1, TOKENS)) % TOKENS,)
        + program[i + 1 :]
    )


class Actor:
    """Factorized categorical REINFORCE, per-slot logits; EMA return baseline."""

    def __init__(self):
        self.logits = np.zeros((LIMIT, TOKENS))
        self.baseline = None
        self.rows = np.arange(LIMIT)

    def probs(self):
        e = np.exp(self.logits - self.logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def update(self, program, weights, rate=0.03):
        grad = -self.probs()
        grad[self.rows, program] += 1
        self.logits += rate * np.asarray(weights).reshape(-1, 1) * grad

    def reinforce(self, program, reward):
        if self.baseline is None:
            self.baseline = reward
        self.update(program, reward - self.baseline)
        self.baseline = 0.95 * self.baseline + 0.05 * reward


def sample(probs, rng):
    return tuple(
        (rng.random(LIMIT)[:, None] > probs.cumsum(axis=1)[:, :-1]).sum(axis=1).tolist()
    )


def direct(method, seed, run):
    rng = random.Random(seed)
    gen = np.random.default_rng(seed)
    actor = Actor()
    probs = actor.probs()
    batch = []
    seen = set()
    cache = []
    incumbent, incumbent_return, failures = None, -math.inf, 0
    while run.available:
        restart = incumbent is None or failures >= 30
        if method in ("cem", "reinforce"):
            program = sample(probs, gen)
        elif method in ("random", "distinct") or restart:
            program = random_program(rng)
            if method == "distinct":
                # At tick zero the memory bit is false, so four mode-3 tokens
                # alias four unconditional tokens on every possible observation.
                program = (rng.randrange(12),) + program[1:]
                if program in seen:
                    continue
                seen.add(program)
        else:
            program = mutate(incumbent, rng)
        run.proposals += 1
        result = None
        if method == "cache_hill":
            # A previously executed program suffices when each move agrees
            # along its entire deterministic trace, including its termination.
            bits = np.left_shift(1, program)
            for masks, old in reversed(cache):
                if (masks & bits[: len(masks)]).all():
                    result = old
                    run.cache_hits += 1
                    break
        if result is None:
            result = run.execute(program)
            if method == "cache_hill":
                cache.append((result.masks, result))
        if method in ("hill", "sideways", "cache_hill"):
            if (
                restart
                or result.reward > incumbent_return
                or (
                    method == "sideways"
                    and result.reward == incumbent_return
                    and program not in seen
                )
            ):
                incumbent, incumbent_return, failures = program, result.reward, 0
            else:
                failures += 1
            seen.add(program)
        elif method == "cem":
            batch.append((result.reward, rng.random(), program))
            if len(batch) == 64:
                elite = np.array([p for _, _, p in sorted(batch, reverse=True)[:13]])
                probs = (
                    0.90 * (elite[:, :, None] == np.arange(TOKENS)).mean(axis=0)
                    + 0.10 / TOKENS
                )
                batch.clear()
        elif method == "reinforce":
            actor.reinforce(program, result.reward)
            probs = actor.probs()
