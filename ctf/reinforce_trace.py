"""Trace-aware credit assignment for CTF playbook construction.

The outcome-only baseline (reinforce.py) multiplies EVERY construction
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

The two methods share construction sampling; their learning rules remain
separate and the committed outcome-only results are regression-tested.
"""
import torch

from .reinforce import Constructor
from .dsl import SIZES
from .credit import TOKEN_RULE, per_rule_values


class TraceConstructor(Constructor):
    """Compatibility name for the constructor with per-token sampling."""


class TraceReinforce:
    def __init__(self, learning_rate=0.001, baseline_decay=0.95, entropy_weight=0.001,
                 gamma=1.0, sizes=SIZES):
        self.network = TraceConstructor(sizes=sizes)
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
        weighted = torch.stack([advantages[TOKEN_RULE[i % len(TOKEN_RULE)]] * logps[i]
                                for i in range(len(logps))]).sum()
        loss = -weighted - self.entropy_weight * entropy
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return program, result
