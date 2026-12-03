"""LS20 from the fixed first screen, exposed through public frames and game actions."""

import hashlib
import importlib.util
import time
from pathlib import Path

import numpy as np
from arcengine import ActionInput, GameAction, GameState

from ..karel_model import Imagined


VERSION = "ls20-9607627b"
SOURCE_HASH = "298c810da2850d557c95d92a2cbd846df29a45d7134e20888617bedf5dafcd92"
FRAME_HASH = "cfe5196fb75182bbcf1368da5c1298bbac7864ebb054d7dd1c9babee229b77a4"
ACTIONS = {f"action{i}": ActionInput(id=GameAction[f"ACTION{i}"]) for i in range(1, 5)}
SENSORS = {f"changedColor{i}": 1 << i for i in range(16)}
HORIZON = 100


def load_game(source):
    path = Path(source)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError(f"Expected the public {VERSION} source file")
    spec = importlib.util.spec_from_file_location("ls20_game", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Ls20


def make_dsl():
    from prog_policies.base import BaseDSL, dsl_nodes as n
    from prog_policies.karel import KarelDSL

    class ScreenDSL(KarelDSL):
        action_probs = dict.fromkeys(ACTIONS, 1 / len(ACTIONS))
        bool_feat_probs = dict.fromkeys(SENSORS, 1 / len(SENSORS))

        def __init__(self):
            nodes = [n.While(), n.If(), n.ITE(), n.Repeat(), n.Concatenate(), n.Not()]
            nodes += [n.Action(name) for name in ACTIONS]
            nodes += [n.BoolFeature(name) for name in SENSORS]
            nodes += [n.ConstInt(i) for i in self.const_int_probs]
            BaseDSL.__init__(self, nodes)

    return ScreenDSL()


def changed_colors(previous, current):
    changed = previous != current
    if not changed.any():
        return 0
    colors = np.union1d(previous[changed], current[changed])
    return sum(1 << int(color) for color in colors)


class ScreenSensors:
    def get_bool_feature(self, name):
        self.queries += 1
        if self.queries > 10000:
            self.crash()
        return bool(self.obs & SENSORS[name])

    # The released WHILE interpreter snapshots at the top of each iteration.
    # An iteration with no intervening action repeats exactly the same input.
    # Equal sensor bits after *different* actions need not mean equal game states.
    def __deepcopy__(self, memo):
        return self.steps

    def __eq__(self, previous_step):
        return self.steps == previous_step


class ImaginedScreen(ScreenSensors, Imagined):
    pass


class Episode(ScreenSensors):
    def __init__(
        self, game_class, target_level=1, *, action_limit=HORIZON, deadline=None
    ):
        self.game = game_class()
        self.target_level = target_level
        self.action_limit = action_limit
        self.deadline = deadline
        self.stop_reason = "program_end"
        self.completed = 0
        initial = self.game.perform_action(ActionInput(id=GameAction.RESET), raw=True)
        self.frame = initial.frame[-1]
        if (
            self.frame.shape != (64, 64)
            or hashlib.sha256(self.frame.tobytes()).hexdigest() != FRAME_HASH
            or initial.state != GameState.NOT_FINISHED
            or initial.levels_completed != 0
            or set(initial.available_actions) != {1, 2, 3, 4}
        ):
            raise ValueError("Unexpected first-level reset")
        self.obs = self.steps = self.queries = 0
        self.done = self.success = False
        self.trace = []

    def crash(self):
        if not self.done:
            self.stop_reason = "interpreter_stop"
            self.done = True

    def is_crashed(self):
        return self.done

    def run_action(self, name):
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            self.stop_reason = "deadline"
            self.done = True
            return
        result = self.game.perform_action(ACTIONS[name], raw=True)
        previous_obs = self.obs
        frame = result.frame[-1]
        self.obs = changed_colors(self.frame, frame)
        self.frame = frame
        self.steps += 1
        reward = result.levels_completed - self.completed
        assert reward in (0, 1)
        self.completed = result.levels_completed
        self.success = result.levels_completed >= self.target_level
        if self.success:
            self.stop_reason = "success"
        elif result.state in (GameState.GAME_OVER, GameState.WIN):
            self.stop_reason = result.state.name.lower()
        elif self.action_limit is not None and self.steps >= self.action_limit:
            self.stop_reason = "action_limit"
        self.done = self.stop_reason != "program_end"
        self.trace.append((previous_obs, name, self.obs, float(reward), self.done))


class Task:
    def __init__(
        self, game_class, dsl, ranker=None, *, target_level=1, action_limit=HORIZON
    ):
        self.game_class = game_class
        self.dsl = dsl
        self.ranker = ranker
        self.target_level = target_level
        self.action_limit = action_limit
        self.deadline = None
        self.events = []

    def evaluate_program(self, program):
        env = Episode(
            self.game_class,
            self.target_level,
            action_limit=self.action_limit,
            deadline=self.deadline,
        )
        for _ in program.run_generator(env):
            if env.done:
                break
        for node in program.get_all_nodes():
            node.reset_state()
        self.events.append(
            dict(
                execution=len(self.events) + 1,
                program=self.dsl.parse_node_to_str(program),
                success=env.success,
                trace=env.trace,
            )
        )
        if self.deadline is not None or self.action_limit is None:
            self.events[-1]["stop_reason"] = env.stop_reason
        if self.ranker is not None:
            self.ranker.model.train(0, 0, env.trace)
            self.ranker.real_programs += 1
        return float(env.completed)
