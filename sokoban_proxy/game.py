"""Jumanji is the sole real evaluator. Traces contain only observable boards."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np
from jumanji.environments.routing.sokoban.env import Sokoban
from jumanji.environments.routing.sokoban.generator import (
    SimpleSolveGenerator,
    convert_level_to_array,
)
from jumanji.environments.routing.sokoban.types import State

LIMIT = 120
TOKENS = 16
DELTAS = (-10, 1, 10, -1)
NAMES = ("simple", "boxoban0", "boxoban1")
FILE_HASH = "674dda499261deface252c90077ae67181b5c7704c235baf0dd0bd2d16bf072e"


def direction(token, wall, box, moved):
    """Four reusable conditional functions with a bound direction and one history bit."""
    d = token % 4
    mode = token // 4
    turn = (mode == 1) & wall | (mode == 2) & box | (mode == 3) & moved
    return (d + turn) % 4


def make_game(name, source):
    if name not in NAMES:
        raise ValueError(name)
    generator = SimpleSolveGenerator()
    if name != "simple":
        data = Path(source).read_bytes()
        if sha256(data).hexdigest() != FILE_HASH:
            raise ValueError("unexpected Boxoban source file")
        levels = re.split(r"(?m)^; \d+\s*\n", data.decode())[1:]
        fixed, variable = convert_level_to_array(
            levels[NAMES.index(name) - 1].strip().splitlines()
        )
        start = jnp.asarray(np.argwhere(np.asarray(variable) == 3)[0], dtype=jnp.int32)

        def generator(key):
            return State(
                key=key,
                fixed_grid=fixed,
                variable_grid=variable,
                agent_location=start,
                step_count=jnp.int32(0),
            )

    return Sokoban(generator=generator, time_limit=LIMIT)


@dataclass
class Trace:
    positions: np.ndarray
    boxes: np.ndarray
    actions: np.ndarray
    reward: float
    success: bool
    peak: int
    final: int
    masks: np.ndarray


class Board:
    def __init__(self, name, source):
        game = make_game(name, source)
        key = jax.random.PRNGKey(0)
        state, ts = game.reset(key)
        grid = np.asarray(ts.observation.grid)
        self.walls = frozenset(
            int(i) for i in np.flatnonzero(grid[:, :, 1].reshape(-1) == 1)
        )
        self.targets = sum(
            1 << int(i) for i in np.flatnonzero(grid[:, :, 1].reshape(-1) == 2)
        )
        self.initial = (
            int(np.where(grid[:, :, 0].reshape(-1) == 3)[0][0]),
            sum(1 << int(i) for i in np.flatnonzero(grid[:, :, 0].reshape(-1) == 4)),
        )
        self.wall_array = np.isin(np.arange(100), tuple(self.walls))
        self.hash = sha256(grid.tobytes()).hexdigest()
        offsets = jnp.array([[-1, 0], [0, 1], [1, 0], [0, -1]])

        def compact(s):
            return (
                10 * s.agent_location[0] + s.agent_location[1],
                jnp.nonzero(s.variable_grid.reshape(-1) == 4, size=4)[0],
            )

        def rollout(program):
            # Reset to the same immutable state; stop calling step after termination.
            def body(carry, token):
                s, moved, done = carry
                p, boxes = compact(s)
                xy = s.agent_location + offsets[token % 4]
                act = direction(
                    token,
                    s.fixed_grid[tuple(xy)] == 1,
                    s.variable_grid[tuple(xy)] == 4,
                    moved,
                )

                def advance(s):
                    n, timestep = game.step(s, act)
                    return (
                        n,
                        timestep.reward,
                        timestep.extras["solved"],
                        timestep.last(),
                    )

                n, reward, solved, ended = jax.lax.cond(
                    done,
                    lambda s: (s, jnp.float32(0), jnp.bool_(False), jnp.bool_(True)),
                    advance,
                    s,
                )
                return (n, jnp.any(n.agent_location != s.agent_location), ended), (
                    p,
                    boxes,
                    act,
                    reward,
                    solved,
                    ~done,
                )

            (last, _, _), trace = jax.lax.scan(
                body, (state, jnp.bool_(False), jnp.bool_(False)), program
            )
            return trace, compact(last)

        # Compile without running an episode. Exclude setup from per-seed timing.
        self.execute = (
            jax.jit(rollout).lower(jax.ShapeDtypeStruct((LIMIT,), jnp.int32)).compile()
        )

    def evaluate(self, program):
        if len(program) != LIMIT or min(program) < 0 or max(program) >= TOKENS:
            raise ValueError("invalid program")
        data, end = self.execute(np.asarray(program, dtype=np.int32))
        pos, boxes, actions, rewards, solved, valid = map(np.asarray, data)
        n = int(valid.sum())
        pos = np.append(pos[:n], int(end[0]))
        boxes = np.vstack((boxes[:n], np.asarray(end[1])))
        counts = np.isin(boxes, [i for i in range(100) if self.targets >> i & 1]).sum(
            axis=1
        )
        # For exact trace reuse: all tokens giving the action at this observed step.
        ahead = pos[:-1, None] + np.tile(DELTAS, 4)
        moved = np.r_[False, np.diff(pos[:-1]) != 0][:, None]
        is_box = (ahead[:, :, None] == boxes[:-1, None, :]).any(axis=2)
        choices = np.arange(TOKENS)[None, :]
        matches = (
            direction(choices, self.wall_array[ahead], is_box, moved)
            == actions[:n, None]
        )
        masks = (matches * (1 << choices)).sum(axis=1)
        # Native rewards are multiples of 0.1; avoid artificial hill improvements.
        return Trace(
            pos,
            boxes,
            actions[:n],
            round(float(rewards.sum()), 1),
            bool(solved.any()),
            int(counts.max()),
            int(counts[-1]),
            masks,
        )
