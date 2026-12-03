import hashlib
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

try:
    from arcengine import GameAction, GameState
except ImportError as exc:
    raise unittest.SkipTest("LS20 tests require arcengine") from exc

from synthesis_study.ls20 import environment


class TwoJumps:
    def __init__(self):
        self.moves = 0

    def perform_action(self, action, raw):
        if action.id == GameAction.RESET:
            self.moves = 0
        else:
            self.moves += 1
        return SimpleNamespace(
            frame=[np.full((64, 64), self.moves, dtype=np.uint8)],
            levels_completed=self.moves // 2,
            state=GameState.NOT_FINISHED,
            available_actions=[1, 2, 3, 4],
        )


class Moves:
    def __init__(self, count):
        self.count = count

    def run_generator(self, env):
        for _ in range(self.count):
            env.run_action("action1")
            yield self

    def get_all_nodes(self):
        return []


class LevelRewardTest(unittest.TestCase):
    def test_timed_search_can_run_past_the_original_action_limit(self):
        class NoJumps(TwoJumps):
            def perform_action(self, action, raw):
                result = super().perform_action(action, raw)
                result.levels_completed = 0
                return result

        dsl = SimpleNamespace(parse_node_to_str=lambda program: str(program.count))
        with patch.object(
            environment, "FRAME_HASH", hashlib.sha256(bytes(64 * 64)).hexdigest()
        ):
            original = environment.Task(NoJumps, dsl)
            original.evaluate_program(Moves(101))
            self.assertEqual(len(original.events[-1]["trace"]), 100)
            task = environment.Task(NoJumps, dsl, action_limit=None)
            task.evaluate_program(Moves(101))
            self.assertEqual(len(task.events[-1]["trace"]), 101)
            self.assertEqual(task.events[-1]["stop_reason"], "program_end")
            task.deadline = 0
            task.evaluate_program(Moves(101))
            self.assertEqual(task.events[-1]["trace"], [])
            self.assertEqual(task.events[-1]["stop_reason"], "deadline")

    def test_continuation_charges_a_new_draw_of_an_old_program(self):
        from synthesis_study.ls20.level_two_scale import ContinuingTask

        dsl = SimpleNamespace(parse_node_to_str=lambda program: str(program.count))
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                environment, "FRAME_HASH", hashlib.sha256(bytes(64 * 64)).hexdigest()
            ),
        ):
            old = environment.Task(TwoJumps, dsl, target_level=2)
            old.evaluate_program(Moves(2))
            source = Path(tmp) / "history.jsonl.gz"
            with gzip.open(source, "wt") as f:
                f.write(json.dumps(old.events[0]) + "\n")
            task = ContinuingTask(TwoJumps, dsl, source, 1)
            self.assertEqual(task.evaluate_program(Moves(2)), 1)
            self.assertEqual(task.real_executions, 0)
            self.assertIsNone(next(task.prior, None))
            self.assertEqual(task.evaluate_program(Moves(2)), 1)
            self.assertEqual(task.real_executions, 1)
            self.assertEqual(task.events[-1]["execution"], 2)

    def test_each_jump_pays_once_and_each_candidate_restarts(self):
        reset_hash = hashlib.sha256(bytes(64 * 64)).hexdigest()
        dsl = SimpleNamespace(parse_node_to_str=lambda program: str(program.count))
        with patch.object(environment, "FRAME_HASH", reset_hash):
            task = environment.Task(TwoJumps, dsl, target_level=2)
            self.assertEqual(task.evaluate_program(Moves(2)), 1)
            self.assertFalse(task.events[-1]["success"])
            self.assertFalse(task.events[-1]["trace"][-1][-1])
            self.assertEqual(task.evaluate_program(Moves(5)), 2)
            self.assertTrue(task.events[-1]["success"])
            trace = task.events[-1]["trace"]
            self.assertEqual([s[3] for s in trace], [0, 1, 0, 1])
            self.assertEqual([s[4] for s in trace], [False, False, False, True])
            self.assertEqual(trace[0][0], 0)
            old = environment.Task(TwoJumps, dsl)
            self.assertEqual(old.evaluate_program(Moves(5)), 1)
            self.assertTrue(old.events[-1]["success"])
            self.assertEqual(len(old.events[-1]["trace"]), 2)
