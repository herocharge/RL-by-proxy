"""Regression checks for the refactored CTF search and accounting code."""
import csv
import copy
import random
import unittest
from pathlib import Path
from types import SimpleNamespace

from ctf.behavior import OBSERVATIONS, behavior_key, trace_signature
from ctf.dsl import Program, random_program, segments_for_hosts
from ctf.env import ChainSpec, evaluate
from ctf.metrics import CountingEvaluator
from ctf.search import COMMITTED_METHODS, run_legacy
from ctf.scaling_study import run_one
from ctf.model_based_study import run_one as run_model_based
from ctf.depth_cem_control import run_one as run_depth_cem
from ctf.world_model import TraceWorldModel
from ctf.validation import REFERENCE


ROOT = Path(__file__).resolve().parents[1]


class CtfStudyTests(unittest.TestCase):
    def test_world_model_uses_only_visible_trace_fields(self):
        program = Program((0,) * 9)
        result = evaluate(program, trace=True)
        records = copy.deepcopy(result.trace)
        for record in records:
            record["state_before"] = {"host": record["state_before"]["host"]}
            record["state_after"] = {"host": record["state_after"]["host"]}
        model = TraceWorldModel(3, 100)
        model.add_result(SimpleNamespace(trace=records))
        imagined = model.rollout(program)
        self.assertEqual(imagined.furthest_host, 0)
        self.assertEqual(len(imagined.steps), 100)

    def test_model_based_planners_count_real_evaluations(self):
        for method in ("model_cem", "beam", "uct"):
            with self.subTest(method=method):
                row, _ = run_model_based(12, "periodic", method, 0, 30, 0.05,
                                         bootstrap=8, batch_size=8)
                self.assertEqual(row["evaluator_calls"], 30)
                self.assertGreater(row["model_queries"], 0)
                self.assertLess(row["thinking_seconds"], 0.1)

    def test_direct_depth_cem_control_counts_evaluations(self):
        row = run_depth_cem(12, 0, 20)
        self.assertEqual(row["evaluator_calls"], 20)
        self.assertGreaterEqual(row["candidate_proposals"], 20)

    def test_call_cap_charges_actual_evaluator_calls_without_time_limit(self):
        for method in ("random", "hill", "hill_sideways", "cem"):
            with self.subTest(method=method):
                row, _ = run_one(12, method, 0, None, reward_mode="periodic", budget=20)
                self.assertEqual(row["evaluator_calls"], 20)
                self.assertEqual(row["candidate_proposals"], 20)

    def test_counting_evaluator_charges_repeats_and_trace_calls(self):
        program = random_program(random.Random(7))
        evaluator = CountingEvaluator(2)
        self.assertEqual(evaluator(program).reward, evaluator(program, trace=True).reward)
        self.assertEqual(evaluator.calls, 2)
        with self.assertRaises(RuntimeError):
            evaluator(program)
        self.assertEqual(evaluator.calls, 2)

    def test_behavior_key_and_trace_signature_match_program_actions(self):
        for seed in range(10):
            program = random_program(random.Random(seed))
            key = behavior_key(program.choices)
            for observation_id, observation in enumerate(OBSERVATIONS):
                self.assertEqual((key >> (2 * observation_id)) & 3, program.act(observation)[0])
            mask, expected = trace_signature(evaluate(program, trace=True))
            self.assertEqual(key & mask, expected)

    def test_longer_chains_are_solvable_with_segmented_programs(self):
        for hosts in (3, 6, 12, 24):
            with self.subTest(hosts=hosts):
                segments = segments_for_hosts(hosts)
                program = Program(REFERENCE.choices * segments)
                result = evaluate(program, trace=True, spec=ChainSpec(hosts))
                self.assertTrue(result.success)
                self.assertEqual(result.furthest_host, hosts - 1)
                self.assertLessEqual(result.steps, ChainSpec(hosts).max_steps)
                mask, expected = trace_signature(result, segments)
                self.assertEqual(behavior_key(program.choices) & mask, expected)

    def test_deep_reward_schedules_have_equal_total_value(self):
        hosts = 12
        program = Program(REFERENCE.choices * segments_for_hosts(hosts))
        none = evaluate(program, spec=ChainSpec(hosts))
        expected = {"late": (10,), "periodic": (2, 5, 8, 10),
                    "dense": tuple(range(2, 11))}
        for mode, checkpoints in expected.items():
            with self.subTest(mode=mode):
                spec = ChainSpec(hosts, deep_reward_mode=mode)
                self.assertEqual(spec.deep_checkpoints, checkpoints)
                result = evaluate(program, trace=True, spec=spec)
                self.assertTrue(result.success)
                self.assertAlmostEqual(result.reward, none.reward + 0.4)
                reached = [name for step in result.trace for name in step["milestones_reached"]
                           if name.startswith("deep")]
                self.assertEqual(len(reached), len(checkpoints))

    def test_committed_500_call_outcomes(self):
        with (ROOT / "results/ctf/per_seed_metrics.csv").open(newline="") as handle:
            committed = {(row["method"], int(row["seed"])): row for row in csv.DictReader(handle)
                         if row["method"] in COMMITTED_METHODS}
        self.assertEqual(len(committed), 15)
        for method in COMMITTED_METHODS:
            for seed in range(5):
                with self.subTest(method=method, seed=seed):
                    rows, summary = run_legacy(method, seed, 500)
                    expected = committed[(method, seed)]
                    first = int(expected["first_success_evaluation"]) if expected["first_success_evaluation"] else None
                    self.assertEqual(len(rows), 500)
                    self.assertEqual(summary["final_best_reward"], float(expected["final_best_reward"]))
                    self.assertEqual(summary["best_success"], expected["best_success"] == "True")
                    self.assertEqual(summary["first_success_evaluation"], first)
                    self.assertEqual(summary["best_program_id"], expected["best_program_id"])
