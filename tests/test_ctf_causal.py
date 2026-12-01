import random
import unittest

from ctf.causal.dsl import Action, Condition, Observation, Program, Rule, random_program, slot_sizes
from ctf.causal.env import Scenario, _instance, evaluate
from ctf.causal.structured import STRATEGY_SIZES, Strategy
from ctf.causal.validation import validate, witness


class ScriptedPolicy:
    def __init__(self, actions):
        self.actions = actions
        self.index = 0

    def act(self, observation):
        action = self.actions[min(self.index, len(self.actions) - 1)]
        self.index += 1
        return action, 0


class CausalBenchmarkTests(unittest.TestCase):
    def test_shared_policy_solves_several_sizes_and_instances(self):
        rows = validate((1, 2, 4, 8), (0, 1, 2))
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(row["success"] and row["deterministic"] for row in rows))
        self.assertTrue(all(row["artifacts"] == 2 * row["levels"] for row in rows))

    def test_key_and_two_artifacts_are_required(self):
        scenario = Scenario(1, 3)
        profile = _instance(scenario).levels[0]
        dependent = "right" if profile.source_side == 0 else "left"
        actions = [Action(f"move_{dependent}"), Action("scan"),
                   Action("inspect_config"),
                   Action("enter", _instance(scenario).entry_methods[
                       3 * profile.branches[1 - profile.source_side].service +
                       profile.branches[1 - profile.source_side].config])]
        result = evaluate(ScriptedPolicy(actions), scenario=scenario,
                          trace=True, max_steps=4)
        self.assertEqual(result.trace[-1]["feedback"], "no_progress")
        self.assertEqual(result.trace[-1]["observation"]["access"], 0)

        class PrematureGate:
            def __init__(self):
                self.attempted = False
                self.reference = witness(scenario)

            def act(self, observation):
                if (observation.location == "hub" and
                        observation.left_done != observation.right_done and
                        not self.attempted):
                    self.attempted = True
                    return Action("open_gate"), -1
                return self.reference.act(observation)

        outcome = evaluate(PrematureGate(), scenario=scenario, trace=True)
        attempted = [record for record in outcome.trace if record["rule_fired"] == -1]
        self.assertEqual(len(attempted), 1)
        self.assertEqual(attempted[0]["feedback"], "no_progress")
        self.assertTrue(outcome.success)

    def test_failure_feedback_does_not_identify_the_cause(self):
        scenario = Scenario(1, 4)
        hidden = _instance(scenario)
        source = hidden.levels[0].source_side
        branch = hidden.levels[0].branches[source]
        correct = hidden.entry_methods[3 * branch.service + branch.config]
        wrong = (correct + 1) % 3
        actions = [Action("move_left" if source == 0 else "move_right"),
                   Action("scan"), Action("inspect_config"), Action("enter", wrong)]
        result = evaluate(ScriptedPolicy(actions), scenario=scenario,
                          trace=True, max_steps=4)
        self.assertEqual(result.trace[-1]["feedback"], "no_progress")
        self.assertEqual(result.trace[-1]["observation"]["service"], branch.service)
        self.assertEqual(result.trace[-1]["observation"]["config"], branch.config)
        self.assertNotIn("entry_methods", result.trace[-1])
        self.assertNotIn("source_side", result.trace[-1]["next_observation"])

    def test_preparation_changes_state_and_matters_later(self):
        scenario = Scenario(1, 5)
        hidden = _instance(scenario)
        side = hidden.levels[0].source_side
        branch = hidden.levels[0].branches[side]
        local_index = 3 * branch.local_a + branch.local_b
        prefix = [Action("move_left" if side == 0 else "move_right"),
                  Action("scan"), Action("inspect_config"),
                  Action("enter", hidden.entry_methods[3 * branch.service + branch.config]),
                  Action("inspect_local")]
        method = Action("escalate", hidden.escalation_methods[local_index])
        correct = hidden.prepare_options[local_index]
        wrong_run = evaluate(ScriptedPolicy(prefix + [Action("prepare", 1 - correct), method]),
                             scenario=scenario, trace=True, max_steps=7)
        right_run = evaluate(ScriptedPolicy(prefix + [Action("prepare", correct), method]),
                             scenario=scenario, trace=True, max_steps=7)
        self.assertEqual(wrong_run.trace[-2]["feedback"], "prepared")
        self.assertEqual(wrong_run.trace[-1]["feedback"], "no_progress")
        self.assertEqual(wrong_run.trace[-1]["observation"]["prepared"], 1 - correct)
        self.assertEqual(right_run.trace[-1]["feedback"], "privileged")

    def test_alternative_user_and_root_routes(self):
        routes = []
        for seed in range(3):
            result = evaluate(witness(Scenario(4, seed)),
                              scenario=Scenario(4, seed), trace=True)
            routes.extend(record["observation"]["access"]
                          for record in result.trace
                          if record["feedback"] == "artifact_collected")
        self.assertIn(1, routes)
        self.assertIn(2, routes)

    def test_stateless_dsl_and_structured_constructor(self):
        policy = Program((Rule((Condition("at_hub"), Condition("left_done", False)),
                               Action("probe_hub_a")),), Action("collect"))
        self.assertEqual(policy.act(Observation(0, 0, 1, "hub"))[0], Action("probe_hub_a"))
        self.assertEqual(policy.act(Observation(1, 0, 1, "left"))[0], Action("collect"))
        sampled = random_program(random.Random(7), rule_count=2)
        self.assertEqual(len(sampled.rules), 2)
        self.assertEqual(len(slot_sizes(2)), 9)
        structured = Strategy(tuple(0 for _ in STRATEGY_SIZES)).program()
        self.assertLessEqual(len(structured.rules), 48)
        scenario = Scenario(2, 0)
        program = witness(scenario)
        first = evaluate(program, scenario=scenario)
        second = evaluate(program, scenario=scenario)
        self.assertEqual((first.success, first.steps, first.reward),
                         (second.success, second.steps, second.reward))

    def test_structured_grammar_can_represent_a_solution(self):
        # Hidden maps are used here solely to validate representability.
        for levels in (1, 2, 4, 8):
            for seed in (0, 1, 2):
                scenario = Scenario(levels, seed)
                hidden = _instance(scenario)
                choices = (hidden.source_sides + hidden.entry_methods +
                           hidden.prepare_options + hidden.escalation_methods)
                result = evaluate(Strategy(choices).program(), scenario=scenario)
                self.assertTrue(result.success, (levels, seed))


if __name__ == "__main__":
    unittest.main()
