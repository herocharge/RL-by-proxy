"""A cyclic subset of the ordinary DSL, using only grammar types and constants."""

from functools import lru_cache

import numpy as np
from prog_policies.base import dsl_nodes as n

from ..policy_search.grammar import Grammar


class CyclicGrammar(Grammar):
    @lru_cache(maxsize=8192)
    def log_prior(self, parent, slot, depth, sequence, tokens):
        logits = super().log_prior(parent, slot, depth, sequence, tokens)
        if parent is n.Program:
            allowed = [
                i for i, node in enumerate(self.templates) if isinstance(node, n.Repeat)
            ]
        elif parent is n.Repeat and depth == 2:
            if slot == 0:
                largest = max(self.dsl.const_int_probs)
                allowed = [
                    i
                    for i, node in enumerate(self.templates)
                    if isinstance(node, n.ConstInt) and node.value == largest
                ]
            else:
                allowed = [
                    i
                    for i, node in enumerate(self.templates)
                    if isinstance(node, n.Concatenate)
                ]
        elif parent is n.Concatenate and depth == 2 and sequence == 2 and slot == 0:
            allowed = [
                i for i, node in enumerate(self.templates) if isinstance(node, n.Action)
            ]
        else:
            return logits
        constrained = np.full_like(logits, -np.inf)
        constrained[allowed] = logits[allowed]
        assert np.isfinite(constrained).any()
        return constrained
