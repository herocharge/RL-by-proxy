import unittest

from ctf.dsl import Program, random_program, mutate
from ctf.env import evaluate
from ctf.validation import REFERENCE
from ctf.credit import per_rule_values, TOKEN_RULE, fired_rule


class CtfEnvTests(unittest.TestCase):
    def test_reference_solves_with_three_checkpoints(self):
        r = evaluate(REFERENCE, trace=True)
        self.assertTrue(r.success)
        checkpoints = sum(len(x["milestones_reached"]) for x in r.trace)
        self.assertEqual(checkpoints, 3)

    def test_determinism_and_reward_accounting(self):
        p = random_program(__import__("random").Random(4))
        a, b = evaluate(p, True), evaluate(p, True)
        self.assertEqual((a.reward, a.success, a.steps), (b.reward, b.success, b.steps))
        self.assertAlmostEqual(a.reward, sum(t["immediate_reward"] for t in a.trace))

    def test_no_short_program_reaches_flag(self):
        # a single-rule playbook cannot chain the five dependent steps
        for pred in range(8):
            for act in range(4):
                for default in range(4):
                    p = Program((pred, act, 0, default, 0, default, 0, default, default))
                    self.assertFalse(evaluate(p).success)


class CreditTests(unittest.TestCase):
    def test_tokens_map_to_rules(self):
        self.assertEqual(TOKEN_RULE, (0, 0, 1, 1, 2, 2, 3, 3, 4))

    def test_solving_chain_credits_every_fired_rule_positively(self):
        values, counts = per_rule_values(evaluate(REFERENCE, trace=True).trace)
        for j in range(5):
            if counts[j] > 0:
                self.assertGreater(values[j], 0.5)  # each fired rule sees the flag downstream

    def test_looping_rule_gets_near_zero_or_negative_credit(self):
        # pops and roots host 0 for the decoy, then loops escalate forever
        trap = Program((1, 3, 1, 1, 4, 0, 4, 2, 1))
        result = evaluate(trap, trace=True)
        self.assertFalse(result.success)
        values, counts = per_rule_values(result.trace)
        loop = counts.index(max(counts))      # the rule that fired most (the loop)
        self.assertLessEqual(values[loop], 0.0)

    def test_return_to_go_is_discountable(self):
        trace = evaluate(REFERENCE, trace=True).trace
        full = per_rule_values(trace, gamma=1.0)[0]
        discounted = per_rule_values(trace, gamma=0.5)[0]
        # heavier discounting lowers early-firing rules' credit toward the late flag
        self.assertLess(discounted[0], full[0])


if __name__ == "__main__":
    unittest.main()
