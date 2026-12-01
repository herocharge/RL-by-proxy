"""Standard nonlearned planners over partial or complete DSL programs."""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

from .behavior import behavior_key
from .dsl import Program
from .search import CEM_BATCH, CEM_ELITE_FRACTION, CEM_SMOOTHING, draw_categorical
from .world_model import TraceWorldModel


def complete(prefix: tuple[int, ...], sizes: tuple[int, ...], rng: random.Random) -> Program:
    return Program(prefix + tuple(rng.randrange(size) for size in sizes[len(prefix):]))


class CandidatePool:
    def __init__(self, seen_behaviors: set[int]):
        self.seen_behaviors = seen_behaviors
        self.candidates: dict[int, tuple[float, float, Program]] = {}
        self.proposals = 0

    def offer(self, program: Program, model: TraceWorldModel, rng: random.Random) -> float | None:
        self.proposals += 1
        key = behavior_key(program.choices)
        if key in self.seen_behaviors:
            return None
        previous = self.candidates.get(key)
        if previous is not None:
            return previous[0]
        score = model.rollout(program).score
        self.candidates[key] = (score, rng.random(), program)
        return score

    def best(self, count: int) -> list[Program]:
        ranked = sorted(self.candidates.values(), key=lambda item: (-item[0], item[1]))
        return [program for _, _, program in ranked[:count]]


@dataclass
class TreeNode:
    prefix: tuple[int, ...]
    visits: int = 0
    total_value: float = 0.0
    children: dict[int, "TreeNode"] = field(default_factory=dict)


def uct_search(model, sizes, rng, deadline, pool, exploration=1.4):
    root = TreeNode(())
    while time.perf_counter() < deadline:
        node = root
        path = [node]
        while len(node.prefix) < len(sizes):
            slot = len(node.prefix)
            if len(node.children) < sizes[slot]:
                unused = [choice for choice in range(sizes[slot]) if choice not in node.children]
                choice = rng.choice(unused)
                child = TreeNode(node.prefix + (choice,))
                node.children[choice] = child
                node = child
                path.append(node)
                break
            node = max(node.children.values(),
                       key=lambda child: (child.total_value / child.visits
                                          + exploration * math.sqrt(math.log(node.visits + 1)
                                                                    / child.visits),
                                          rng.random()))
            path.append(node)
        program = complete(node.prefix, sizes, rng)
        score = pool.offer(program, model, rng)
        if score is None:
            score = 0.0
        for member in path:
            member.visits += 1
            member.total_value += score


def beam_search(model, sizes, rng, deadline, pool, width=8, completions=2):
    beam = [(0.0, (), rng.random())]
    for slot, size in enumerate(sizes):
        if time.perf_counter() >= deadline:
            break
        expanded = []
        for _, prefix, _ in beam:
            for choice in range(size):
                next_prefix = prefix + (choice,)
                values = []
                for _ in range(completions):
                    program = complete(next_prefix, sizes, rng)
                    score = pool.offer(program, model, rng)
                    if score is not None:
                        values.append(score)
                    if time.perf_counter() >= deadline:
                        break
                if values:
                    expanded.append((sum(values) / len(values), next_prefix, rng.random()))
                if time.perf_counter() >= deadline:
                    break
            if time.perf_counter() >= deadline:
                break
        if not expanded:
            break
        beam = sorted(expanded, key=lambda item: (-item[0], item[2]))[:width]


def cem_search(model, sizes, rng, deadline, pool, probabilities):
    while time.perf_counter() < deadline:
        batch = []
        for _ in range(CEM_BATCH):
            choices = tuple(draw_categorical(probability, rng) for probability in probabilities)
            program = Program(choices)
            score = pool.offer(program, model, rng)
            if score is not None:
                batch.append((score, rng.random(), program))
            if time.perf_counter() >= deadline:
                break
        if not batch:
            break
        elite_count = max(1, math.ceil(CEM_ELITE_FRACTION * len(batch)))
        elites = sorted(batch, key=lambda item: (-item[0], item[1]))[:elite_count]
        for slot, size in enumerate(sizes):
            probabilities[slot] = [
                (1 - CEM_SMOOTHING) * sum(program.choices[slot] == choice
                                          for _, _, program in elites) / elite_count
                + CEM_SMOOTHING / size
                for choice in range(size)]


def plan(method: str, model: TraceWorldModel, sizes: tuple[int, ...],
         rng: random.Random, seconds: float, seen_behaviors: set[int],
         count: int, probabilities=None):
    """Return model-ranked complete programs and the number considered."""
    deadline = time.perf_counter() + max(0.0, seconds)
    pool = CandidatePool(seen_behaviors)
    if method == "uct":
        uct_search(model, sizes, rng, deadline, pool)
    elif method == "beam":
        beam_search(model, sizes, rng, deadline, pool)
    elif method == "model_cem":
        if probabilities is None:
            raise ValueError("model_cem needs persistent slot distributions")
        cem_search(model, sizes, rng, deadline, pool, probabilities)
    else:
        raise ValueError(method)
    return pool.best(count), pool.proposals
