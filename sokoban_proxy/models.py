"""Online observable transition learning and construction in the learned model.

No environment step, feasibility solver, reference actions or solutions here.
"""

from collections import defaultdict
import math
import random
import time
import numpy as np

from .baselines import Actor, random_program, sample
from .game import DELTAS, LIMIT, TOKENS, direction

METHODS = ("memory_beam", "model_beam", "model_cem", "model_uct", "model_actor")
BITS = tuple(1 << i for i in range(100))


class Dynamics:
    def __init__(self, board, exact=False):
        self.walls, self.targets, self.initial = (
            board.walls,
            board.targets,
            board.initial,
        )
        self.exact = exact
        self.cases, self.replay = {}, {}
        self.cells = {}
        for p in range(100):
            if p in self.walls:
                continue
            for a, d in enumerate(DELTAS):
                ahead = p + d
                far = p + 2 * d
                self.cells[p, a] = (
                    ahead,
                    BITS[ahead] if 0 <= ahead < 100 else 0,
                    BITS[far] if 0 <= far < 100 else 0,
                    int(ahead in self.walls or not 0 <= ahead < 100),
                    int(far in self.walls or not 0 <= far < 100),
                )

    def key(self, cells, boxes):
        _, front, far, wall1, wall2 = cells
        return (wall1 | (2 if boxes & front else 0), wall2 | (2 if boxes & far else 0))

    def predict(self, state, action):
        p, b = state
        if self.exact:
            return self.replay.get((p, b, action))
        cells = self.cells[p, action]
        edit = self.cases.get(self.key(cells, b))
        if edit is None:
            return None
        advance, flip1, flip2 = edit
        ahead, front, far, _, _ = cells
        return (
            ahead if advance else p,
            b ^ (front if flip1 else 0) ^ (far if flip2 else 0),
        )

    def observe(self, trace, run):
        boards = [sum(BITS[int(x)] for x in row) for row in trace.boxes]
        updates = []
        for t, act in enumerate(trace.actions):
            p, b = int(trace.positions[t]), boards[t]
            n, after = int(trace.positions[t + 1]), boards[t + 1]
            a = int(act)
            cells = self.cells[p, a]
            guess = self.predict((p, b), a)
            run.predictions += 1
            run.correct += int(guess == (n, after))
            run.unknown += int(guess is None)
            if b != after:
                run.pushes += 1
                run.correct_pushes += int(guess == (n, after))
            if (p, b, a) not in self.replay:
                run.unseen += 1
                run.unseen_correct += int(guess == (n, after))
            changed = b ^ after
            if changed & ~(cells[1] | cells[2]):
                raise ValueError("observation change outside model representation")
            updates.append(
                (
                    (p, b, a),
                    (n, after),
                    self.key(cells, b),
                    (n != p, bool(changed & cells[1]), bool(changed & cells[2])),
                )
            )
        # All predictions above preceded training on this execution.
        for key, out, local, edit in updates:
            self.replay[key] = out
            if local in self.cases and self.cases[local] != edit:
                raise ValueError("conflicting observed local transitions")
            self.cases[local] = edit

    def advance(self, state, moved, token):
        p, b = state
        d = token % 4
        _, front, _, wall, _ = self.cells[p, d]
        a = direction(token, bool(wall), bool(b & front), moved)
        nxt = self.predict(state, a)
        # Unseen transitions default to unchanged for planning only.
        return state if nxt is None else nxt

    def score(self, state, steps):
        boxes = (state[1] & self.targets).bit_count()
        initial = (self.initial[1] & self.targets).bit_count()
        return (
            boxes - initial + 10 - 0.1 * steps
            if boxes == 4
            else boxes - initial - 0.1 * LIMIT
        )

    def rollout(self, state, moved, suffix, depth, run):
        """Score an entire completion, continuing from its cached prefix."""
        run.imagined += 1
        steps = 0
        if state[1] != self.targets:
            for token in suffix:
                nxt = self.advance(state, moved, token)
                moved = nxt[0] != state[0]
                state = nxt
                steps += 1
                if state[1] == self.targets:
                    break
        run.model_steps += steps
        return self.score(state, depth + steps)


def consider(pool, program, value, rng):
    if program not in pool:
        pool[program] = (value, rng.random())


def beam(model, rng, run, deadline, pool, actor=None):
    # Compare children of a prefix under two common suffixes. Merge prefixes
    # only if their depth, observed board and previous-motion bit are equal.
    frontier = [((), model.initial, False)]
    probs = actor.probs() if actor is not None else None
    for depth in range(LIMIT):
        candidates = {}
        for prefix, state, moved in frontier:
            if time.perf_counter() >= deadline:
                return
            suffixes = [
                tuple(rng.choices(range(TOKENS), k=LIMIT - depth - 1)) for _ in range(2)
            ]
            tokens = list(range(TOKENS))
            rng.shuffle(tokens)
            if probs is not None:
                # Sample one action representative according to the learned policy.
                tokens.sort(
                    key=lambda t: rng.random() ** (1 / max(probs[depth, t], 1e-8)),
                    reverse=True,
                )
            by_outcome = {}
            for token in tokens:
                nxt = model.advance(state, moved, token)
                run.model_steps += 1
                by_outcome.setdefault((nxt, nxt[0] != state[0]), token)
            values = []
            for (nxt, m), token in by_outcome.items():
                child = prefix + (token,)
                scores = []
                for suffix in suffixes:
                    score = model.rollout(nxt, m, suffix, depth + 1, run)
                    consider(pool, child + suffix, score, rng)
                    scores.append(score)
                mean = sum(scores) / len(scores)
                values.append((token, mean))
                key = nxt, m
                candidate = (
                    mean,
                    model.score(nxt, depth + 1),
                    rng.random(),
                    child,
                    nxt,
                    m,
                )
                if key not in candidates or candidate[:3] > candidates[key][:3]:
                    candidates[key] = candidate
            if actor is not None:
                # Counterfactual preferences at this slot from matched completions.
                avg = sum(v for _, v in values) / len(values)
                for token, v in values:
                    actor.logits[depth, token] += 0.03 * (v - avg)
        if not candidates:
            return
        ordered = sorted(candidates.values(), reverse=True)[:8]
        frontier = [(c, s, m) for _, _, _, c, s, m in ordered if s[1] != model.targets]
        if not frontier:
            return


def cem(model, rng, gen, run, deadline, pool):
    probs = np.full((LIMIT, TOKENS), 1 / TOKENS)
    for _ in range(12):
        batch = []
        for i in range(32):
            if time.perf_counter() >= deadline:
                return
            p = sample(probs, gen)
            value = model.rollout(model.initial, False, p, 0, run)
            consider(pool, p, value, rng)
            batch.append((value, rng.random(), p))
        elite = np.array([p for _, _, p in sorted(batch, reverse=True)[:7]])
        probs = (
            0.9 * (elite[:, :, None] == np.arange(TOKENS)).mean(axis=0) + 0.1 / TOKENS
        )


def uct(model, rng, run, deadline, pool):
    totals = defaultdict(float)
    visits = defaultdict(int)
    for _ in range(512):
        if time.perf_counter() >= deadline:
            return
        prefix = ()
        state = model.initial
        moved = False
        path = [prefix]
        while len(prefix) < LIMIT and state[1] != model.targets:
            children = [prefix + (t,) for t in range(TOKENS)]
            fresh = [p for p in children if p not in visits]
            if fresh:
                child = rng.choice(fresh)
            else:
                child = max(
                    children,
                    key=lambda c: (
                        totals[c] / visits[c]
                        + math.sqrt(2 * math.log(visits[prefix]) / visits[c])
                    ),
                )
            nxt = model.advance(state, moved, child[-1])
            run.model_steps += 1
            moved = nxt[0] != state[0]
            state = nxt
            prefix = child
            path.append(child)
            if fresh:
                break
        suffix = tuple(rng.choices(range(TOKENS), k=LIMIT - len(prefix)))
        value = model.rollout(state, moved, suffix, len(prefix), run)
        consider(pool, prefix + suffix, value, rng)
        for p in path:
            visits[p] += 1
            totals[p] += value


def model_search(method, seed, run, thinking_seconds, warmup=8, diagnostic_pairs=4):
    rng = random.Random(seed)
    gen = np.random.default_rng(seed)
    model = Dynamics(run.board, method == "memory_beam")
    if method == "oracle_beam":
        # Privileged diagnostic: public Sokoban mechanics, no calls to Jumanji.
        for front in range(3):
            for far in range(3):
                push = front == 2 and far == 0
                model.cases[front, far] = (front == 0 or push, push, push)
    actor = Actor() if method in ("model_actor", "prefix_actor") else None
    seen = set()

    def deploy(program, on_policy=False):
        run.proposals += 1
        trace = run.execute(program)
        model.observe(trace, run)
        seen.add(program)
        if method == "model_actor" or (method == "prefix_actor" and on_policy):
            actor.reinforce(program, trace.reward)
        return trace

    # Identical first eight actual executions; no data or estimates across seeds.
    for _ in range(warmup):
        if not run.available:
            return
        deploy(random_program(rng))
    # Prospective paired rankings. Both real labels consume the search budget.
    # The first board's training data for a pair cannot affect either prediction.
    for _ in range(diagnostic_pairs):
        if not run.available:
            return
        p = random_program(rng)
        i = rng.randrange(24)
        q = p[:i] + ((p[i] + rng.randrange(1, TOKENS)) % TOKENS,) + p[i + 1 :]
        start = time.perf_counter()
        if thinking_seconds - run.thinking < 0.003:
            break
        a = model.rollout(model.initial, False, p, 0, run)
        b = model.rollout(model.initial, False, q, 0, run)
        run.thinking += time.perf_counter() - start
        r = deploy(p)
        if not run.available:
            return
        s = deploy(q)
        if r.reward != s.reward:
            run.rank_pairs += 1
            run.rank_ties += int(a == b)
            run.rank_correct += int((r.reward - s.reward) * (a - b) > 0)
    while run.available:
        pool = {}
        remaining = thinking_seconds - run.thinking
        if remaining > 0.004:
            start = time.perf_counter()
            # Spend the pool in up to four substantial planning rounds.
            deadline = start + min(remaining, thinking_seconds / 4)
            if method == "prefix_actor":
                from .controls import train_prefix_actor

                train_prefix_actor(model, actor, gen, run, deadline)
            elif method == "model_cem":
                cem(model, rng, gen, run, deadline, pool)
            elif method == "model_uct":
                uct(model, rng, run, deadline, pool)
            else:
                beam(model, rng, run, deadline, pool, actor)
            run.thinking += time.perf_counter() - start
        if pool:
            ranked = sorted(pool, key=pool.get, reverse=True)
            planned = [p for p in ranked if p not in seen][:4]
        else:
            planned = []
        for p in planned:
            if not run.available:
                return
            deploy(p)
        if run.available:
            p = random_program(rng) if actor is None else sample(actor.probs(), gen)
            deploy(p, on_policy=actor is not None)
