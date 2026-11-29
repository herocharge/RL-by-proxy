import random
import unittest
from statistics import mean

from net_dsl import Program, random_program, mutate
from net_env import (evaluate, random_target, oracle_program, oracle_from_recon,
                     recon, success_rate, Target)


class TargetDistributionTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(0)
        self.targets = [random_target(rng, 2, 5) for _ in range(200)]

    def test_oracle_beats_any_fixed_playbook(self):
        fixed = oracle_program(Target((0,), (0, 1, 2), 1.0, 1.0))
        oracle = mean(success_rate(oracle_program(t), t, 20) for t in self.targets)
        fixed_rate = mean(success_rate(fixed, t, 20) for t in self.targets)
        self.assertGreater(oracle, fixed_rate + 0.3)

    def test_no_universal_playbook(self):
        fixed = oracle_program(Target((0,), (0, 1, 2), 1.0, 1.0))
        self.assertLess(mean(success_rate(fixed, t, 20) for t in self.targets), 0.5)

    def test_recon_is_monotonically_informative(self):
        def zero_shot(cov):
            return mean(success_rate(oracle_from_recon(recon(t, cov, 1)), t, 20) for t in self.targets)
        self.assertLess(zero_shot(0.0), zero_shot(0.5))
        self.assertLess(zero_shot(0.5), zero_shot(1.0))

    def test_knowing_sigma_is_necessary_but_not_sufficient(self):
        # on a hard target the full-sigma oracle still fails a meaningful fraction of the time
        hard = next(t for t in self.targets if t.reliability == 0.5 and t.defense == 0.5)
        rate = success_rate(oracle_program(hard), hard, 200)
        self.assertGreater(rate, 0.0)
        self.assertLess(rate, 0.8)

    def test_single_execution_is_noisy(self):
        hard = next(t for t in self.targets if t.reliability == 0.5 and t.defense == 0.5)
        outcomes = {evaluate(oracle_program(hard), hard, seed=s).success for s in range(30)}
        self.assertEqual(outcomes, {True, False})   # both outcomes occur -> stochastic


class MechanicsTests(unittest.TestCase):
    def test_determinism_given_seed(self):
        p = random_program(random.Random(5))
        t = random_target(random.Random(9), 2, 4)
        a, b = evaluate(p, t, True, seed=3), evaluate(p, t, True, seed=3)
        self.assertEqual((a.reward, a.success, a.steps), (b.reward, b.success, b.steps))
        self.assertAlmostEqual(a.reward, sum(x["immediate_reward"] for x in a.trace))

    def test_mutation_changes_one_component(self):
        p = random_program(random.Random(3))
        q = mutate(p, random.Random(7))
        self.assertEqual(sum(x != y for x, y in zip(p.choices, q.choices)), 1)

    def test_every_host_must_be_exploited(self):
        no_exploit = Program((3, 4, 1, 5, 7, 0, 4, 0, 5, 0, 6, 0, 0))  # only scan/advance/escalate
        t = Target((0, 1), (0, 1, 2), 1.0, 1.6)
        r = evaluate(no_exploit, t, trace=True, seed=0)
        self.assertFalse(any(a >= 1 for x in r.trace for a in x["state_after"]["access"]))


if __name__ == "__main__":
    unittest.main()
