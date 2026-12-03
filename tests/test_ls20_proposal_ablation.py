import unittest
from types import SimpleNamespace

try:
    import torch
    from synthesis_study.ls20.neural_dynamics import NeuralEnsemble, features
    from synthesis_study.ls20.proposal_ablation import RewardedPrograms
except ImportError as exc:
    raise unittest.SkipTest("Requires the LS20 experiment environment") from exc


class ProposalAblationTest(unittest.TestCase):
    def test_neural_inputs_and_online_predictions(self):
        key = (((5, "action2"),), 0, "action4")
        x = features(key).reshape(5, 20)
        self.assertEqual(x[:3].sum(), 0)
        self.assertEqual(x[3].nonzero()[0].tolist(), [0, 2, 17])
        self.assertEqual(x[4].nonzero()[0].tolist(), [19])
        model = NeuralEnsemble(17)
        self.assertEqual(model.predict(*key), ((0, 0.0, False), 0.0))
        model.learn([(5, "action2", 0, 0, False), (0, "action4", 4096, 1, False)])
        self.assertEqual(model.predict(*key), model.outcomes([key])[0][:2])
        self.assertGreater(model.updates, 0)

    def test_imitation_requires_real_reward_and_keeps_unique_programs(self):
        queue = RewardedPrograms(0)
        batch = SimpleNamespace(
            choices=torch.tensor([[0, 1, 0]]),
            active=torch.tensor([[True, True, False]]),
            priors=torch.zeros(1, 3, 2),
        )
        queue.observe("p", 0, batch, 0)
        self.assertIsNone(queue.loss(None))
        for i in range(17):
            queue.observe(str(i), 1, batch, 0)
        queue.observe("1", 1, batch, 0)
        self.assertEqual(len(queue.examples), 16)
        self.assertNotIn("0", queue.examples)
        self.assertEqual(len(queue.examples["1"][1]), 2)
