import unittest

from ctf.evidence.dsl import Action, Condition, Observation, Program, Rule, random_program
from ctf.evidence.env import Scenario, evaluate
from ctf.evidence.structured import ENTRY_CONTEXTS, Strategy
from ctf.evidence.validation import validate, witness


class ScriptedPolicy:
    def __init__(self, actions):
        self.actions = actions
        self.index = 0

    def act(self, observation):
        action = self.actions[min(self.index, len(self.actions) - 1)]
        self.index += 1
        return action, 0


class EvidenceBenchmarkTests(unittest.TestCase):
    def test_shared_policy_solves_sizes_and_instances(self):
        rows = validate((3, 6, 12, 24), (0, 1, 2))
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(row["success"] and row["deterministic"] for row in rows))
        self.assertTrue(all(row["steps"] < row["max_steps"] for row in rows))
        self.assertTrue(any(row["user_level_shortcuts"] > 0 for row in rows))

    def test_evidence_is_visible_only_after_probing_and_order_matters(self):
        program = ScriptedPolicy([
            Action("inspect_config"), Action("scan"), Action("enter", 0),
            Action("inspect_config"), Action("enter", 0),
        ])
        result = evaluate(program, scenario=Scenario(3), trace=True, max_steps=5)
        records = result.trace
        self.assertEqual(records[0]["feedback"], "need_scan")
        self.assertIsNone(records[0]["observation"]["service"])
        self.assertIsNotNone(records[1]["next_observation"]["service"])
        self.assertIsNone(records[2]["observation"]["config"])
        self.assertEqual(records[2]["feedback"], "need_public_evidence")
        self.assertIsNotNone(records[3]["next_observation"]["config"])
        self.assertNotIn("profiles", records[3])
        self.assertNotIn("entry_method", records[3]["next_observation"])

    def test_two_fact_guard_changes_action(self):
        program = Program((Rule((Condition("service_0"), Condition("config_1")),
                                Action("enter", 1)),), Action("scan"))
        matching = Observation(0, 3, service=0, config=1)
        other = Observation(0, 3, service=0, config=0)
        self.assertEqual(program.act(matching)[0], Action("enter", 1))
        self.assertEqual(program.act(other)[0], Action("scan"))

    def test_shortcut_and_root_paths_both_occur(self):
        result = evaluate(witness(), scenario=Scenario(12, 0), trace=True)
        routes = [record for record in result.trace
                  if record["feedback"] == "route_collected"]
        self.assertTrue(result.success)
        self.assertTrue(any(record["observation"]["access"] == 1 for record in routes))
        self.assertTrue(any(record["observation"]["access"] == 2 for record in routes))
        entry_methods = {record["action"]["method"] for record in result.trace
                         if record["feedback"] == "foothold"}
        self.assertEqual(entry_methods, {0, 1, 2})

    def test_structured_constructor_can_represent_a_shared_solution(self):
        choices = tuple((service + config) % 3 for service, config in ENTRY_CONTEXTS)
        strategy = Strategy(choices + (0, 1, 2, 1))
        for hosts in (3, 12, 24):
            with self.subTest(hosts=hosts):
                result = evaluate(strategy.program(), scenario=Scenario(hosts, 1))
                self.assertTrue(result.success)
                self.assertLess(result.steps, Scenario(hosts, 1).max_steps)

    def test_final_flag_still_requires_root(self):
        base = witness()

        class PrematureCollector:
            def act(self, observation):
                if observation.fact("final") and observation.fact("user"):
                    return Action("collect"), 0
                return base.act(observation)

        result = evaluate(PrematureCollector(), scenario=Scenario(6), trace=True)
        self.assertFalse(result.success)
        self.assertEqual(result.furthest_host, 5)
        self.assertEqual(result.trace[-1]["feedback"], "need_root")

    def test_reset_reward_modes_and_categorical_codec(self):
        scenario = Scenario(6, 1)
        a = evaluate(witness(), scenario=scenario)
        b = evaluate(witness(), scenario=scenario)
        sparse = evaluate(witness(), scenario=Scenario(6, 1, "terminal"))
        self.assertEqual((a.success, a.steps, a.reward),
                         (b.success, b.steps, b.reward))
        self.assertTrue(sparse.success)
        self.assertEqual(sparse.steps, a.steps)
        self.assertLess(sparse.reward, a.reward)
        sampled = random_program(__import__("random").Random(7))
        self.assertEqual(len(sampled.rules), 18)
        self.assertLessEqual(len(sampled.rules[0].conditions), 2)


if __name__ == "__main__":
    unittest.main()
