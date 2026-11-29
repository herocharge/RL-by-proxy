import random
import unittest
from statistics import mean

from net_g import GroundTruthG, NUM_EXPLOITS, D_BITS
from net_env import random_target, oracle_plan, success_rate, evaluate, recon, Target


def knn_heldout_acc(order, train_frac=0.6, seed=0):
    g = GroundTruthG(order, seed=1)
    labels = g.all_labels()
    fps = list(labels); random.Random(seed).shuffle(fps)
    ntr = int(len(fps) * train_frac); train, test = fps[:ntr], fps[ntr:]

    def pred(x):
        best, bd = None, 99
        for t in train:
            dd = bin(x ^ t).count("1")
            if dd < bd:
                bd, best = dd, t
        return labels[best]
    return sum(pred(x) == labels[x] for x in test) / len(test)


class StructureKnobTests(unittest.TestCase):
    def test_g_is_deterministic_and_in_range(self):
        g = GroundTruthG(order=3, seed=1)
        for fp in (0, 1, 123, 255):
            self.assertEqual(g(fp), g(fp))
            self.assertTrue(0 <= g(fp) < NUM_EXPLOITS)

    def test_order_knob_controls_learnability(self):
        low = mean(knn_heldout_acc(1, seed=s) for s in range(5))
        high = mean(knn_heldout_acc(D_BITS, seed=s) for s in range(5))
        self.assertGreater(low, 0.6)                 # NN learns g and generalizes at low order
        self.assertLess(high, 1 / NUM_EXPLOITS)      # NN fails (worse than chance) at high order
        self.assertGreater(low, high + 0.4)


class EnvTests(unittest.TestCase):
    def setUp(self):
        self.g = GroundTruthG(order=3, seed=1)

    def test_knowing_g_is_necessary_but_not_sufficient(self):
        t = random_target(random.Random(0), 3, 3, reliability_choices=(0.6,))
        rate = success_rate(oracle_plan(t, self.g), t, self.g, 200)
        self.assertGreater(rate, 0.0)
        self.assertLess(rate, 1.0)                    # stochastic: full-g oracle still fails sometimes
        perfect = random_target(random.Random(0), 3, 3, reliability_choices=(1.0,))
        self.assertEqual(success_rate(oracle_plan(perfect, self.g), perfect, self.g, 20), 1.0)

    def test_failure_rate_tracks_chain_length_at_fixed_reliability(self):
        def rate(n):
            ts = [random_target(random.Random(100 + i), n, n, (0.8,)) for i in range(120)]
            return mean(success_rate(oracle_plan(t, self.g), t, self.g, 30) for t in ts)
        self.assertGreater(rate(2), rate(5))          # length moves failure rate, not ambiguity

    def test_trace_localizes_failure(self):
        # reliability 1.0 so the prefix always lands; corrupt one host -> stop exactly there
        t = random_target(random.Random(3), 4, 4, (1.0,))
        plan = list(oracle_plan(t, self.g))
        plan[2] = (plan[2] + 1) % NUM_EXPLOITS        # wrong exploit at host 2
        r = evaluate(tuple(plan), t, self.g, seed=0)
        self.assertFalse(r.success)
        self.assertEqual(r.stop_depth, 2)
        self.assertEqual(r.fail_reason, "wrong")
        self.assertTrue(all(r.trace[i]["landed"] for i in range(2)))   # prefix confirmed correct

    def test_recon_full_coverage_reveals_fingerprints(self):
        t = random_target(random.Random(7), 3, 3)
        rc = recon(t, coverage=1.0)
        self.assertEqual(rc.fingerprints, t.fingerprints)

    def test_determinism_given_seed(self):
        t = random_target(random.Random(9), 2, 4)
        plan = oracle_plan(t, self.g)
        a, b = evaluate(plan, t, self.g, seed=3), evaluate(plan, t, self.g, seed=3)
        self.assertEqual((a.success, a.stop_depth, a.fail_reason), (b.success, b.stop_depth, b.fail_reason))


if __name__ == "__main__":
    unittest.main()
