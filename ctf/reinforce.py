"""Reward-only autoregressive constructor for CTF playbooks, trained with REINFORCE.

Generalized version of reinforce.py: the number of predicates and actions (and
thus the per-slot head sizes) are read from the CTF DSL, so the same constructor
works for any decision-list DSL whose predicate and action counts differ.
"""
import torch
from torch import nn
from torch.distributions import Categorical
from .dsl import Program, SIZES, NUM_PRED, NUM_ACT


class Constructor(nn.Module):
    def __init__(self, num_pred=NUM_PRED, num_act=NUM_ACT, sizes=SIZES, hidden=64,
                 program_factory=Program):
        super().__init__()
        assert num_pred != num_act, "head is selected by slot size; counts must differ"
        self.num_pred, self.num_act, self.sizes = num_pred, num_act, sizes
        self.program_factory = program_factory
        self.embedding = nn.Embedding(1 + num_pred + num_act, 32)  # 0=start token
        self.gru = nn.GRUCell(32, hidden)
        self.predicate_head = nn.Linear(hidden, num_pred)
        self.action_head = nn.Linear(hidden, num_act)

    def sample_tokens(self):
        device = next(self.parameters()).device
        h = torch.zeros(1, self.gru.hidden_size, device=device)
        previous = torch.tensor([0], device=device)
        choices, logps, entropies = [], [], []
        for size in self.sizes:
            h = self.gru(self.embedding(previous), h)
            logits = (self.predicate_head(h) if size == self.num_pred else self.action_head(h)).squeeze(0)
            distribution = Categorical(logits=logits)
            choice = distribution.sample()
            choices.append(int(choice.item()))
            logps.append(distribution.log_prob(choice))
            entropies.append(distribution.entropy())
            token = (1 + choices[-1]) if size == self.num_pred else (1 + self.num_pred + choices[-1])
            previous = torch.tensor([token], device=device)
        return self.program_factory(tuple(choices)), logps, torch.stack(entropies).sum()

    def sample(self):
        program, logps, entropy = self.sample_tokens()
        return program, torch.stack(logps).sum(), entropy


class Reinforce:
    def __init__(self, learning_rate=0.001, baseline_decay=0.95, entropy_weight=0.001,
                 sizes=SIZES, network=None):
        self.network = Constructor(sizes=sizes) if network is None else network
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        self.baseline = None
        self.baseline_decay = baseline_decay
        self.entropy_weight = entropy_weight

    def sample_and_update(self, evaluator):
        program, logp, entropy = self.network.sample()
        result = evaluator(program)
        prior_baseline = 0.0 if self.baseline is None else self.baseline
        loss = -(result.reward - prior_baseline) * logp - self.entropy_weight * entropy
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.baseline = (result.reward if self.baseline is None else
                         self.baseline_decay * self.baseline + (1 - self.baseline_decay) * result.reward)
        return program, result
