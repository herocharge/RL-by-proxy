"""Trace-aware credit assignment for CTF playbook construction.

The outcome-only baseline (ctf_reinforce.py) multiplies EVERY construction
choice by the single completed return G, so it cannot tell which rule mattered:
a playbook that pops and roots the first host for the +0.2 decoy reinforces all
nine choices equally, cementing the trap.

This method instead reads the execution trace. Each of the five construction
slots (four rules + the default) is a rule the executing playbook can fire. We
compute, per rule, the mean return-to-go over the execution steps where that
rule fired, and use it as that rule's advantage. The two construction tokens
belonging to a rule (its predicate and action) are weighted by that rule's
advantage rather than by the program-level return. A rule that pivots to the
next host and thereby reaches the flag earns the +1.0 in its return-to-go and is
strongly reinforced; a default rule that merely loops earns near-zero return-to-
go and is pushed down. This is cross-trajectory credit assignment: the execution
trajectory informs the construction policy gradient.

ctf_reinforce.py is deliberately left unchanged so the outcome-only baseline
remains reproducible.
"""
import torch
from torch.distributions import Categorical

from ctf_dsl import Program
from ctf_reinforce import Constructor
from ctf_credit import TOKEN_RULE, per_rule_values


class TraceConstructor(Constructor):
    """Same network as the baseline, but sample() exposes per-token log-probs."""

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
        return Program(tuple(choices)), logps, torch.stack(entropies).sum()


class TraceReinforce:
    def __init__(self, learning_rate=0.001, baseline_decay=0.95, entropy_weight=0.001, gamma=1.0):
        self.network = TraceConstructor()
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        self.baselines = [None] * 5   # per-rule EMA baseline
        self.baseline_decay = baseline_decay
        self.entropy_weight = entropy_weight
        self.gamma = gamma

    def _rule_advantages(self, result):
        values, _ = per_rule_values(result.trace, self.gamma)
        advantages = [0.0] * 5
        for j in range(5):
            if values[j] is None:          # rule never fired: no trace signal, no update
                continue
            prior = values[j] if self.baselines[j] is None else self.baselines[j]
            advantages[j] = values[j] - prior
            self.baselines[j] = (values[j] if self.baselines[j] is None
                                 else self.baseline_decay * self.baselines[j] + (1 - self.baseline_decay) * values[j])
        return advantages

    def sample_and_update(self, evaluator):
        program, logps, entropy = self.network.sample_tokens()
        result = evaluator(program, trace=True)      # trace required for credit
        advantages = self._rule_advantages(result)
        weighted = torch.stack([advantages[TOKEN_RULE[i]] * logps[i] for i in range(9)]).sum()
        loss = -weighted - self.entropy_weight * entropy
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return program, result
