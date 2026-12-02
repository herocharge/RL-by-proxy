"""Expand the next typed hole using the released DSL and its production weights."""

import copy
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from prog_policies.base import dsl_nodes as nodes


class Grammar:
    def __init__(self, dsl, settings):
        self.dsl = dsl
        self.settings = settings
        self.templates = dsl.nodes_list
        self.rules = dsl.prod_rules
        self.cost = [len(dsl.parse_node_to_str(n).split()) - 1 for n in self.templates]
        self.binding_prob = []
        for n in self.templates:
            if isinstance(n, nodes.Action):
                p = dsl.action_probs[n.name]
            elif isinstance(n, nodes.BoolFeature):
                p = dsl.bool_feat_probs[n.name]
            elif isinstance(n, nodes.ConstInt):
                p = dsl.const_int_probs[n.value]
            else:
                p = 1.0
            self.binding_prob.append(p)

    @lru_cache(maxsize=8192)
    def log_prior(self, parent, slot, depth, sequence, tokens):
        by_type = self.dsl.get_dsl_nodes_probs(parent.children_types[slot])
        allowed = self.rules[parent][slot]
        logits = np.full(len(self.templates), -np.inf, dtype=np.float32)
        for i, n in enumerate(self.templates):
            if (
                type(n) not in allowed
                or depth + n.node_depth > self.settings["max_depth"]
                or tokens + self.cost[i] > self.settings["max_tokens"]
                or (
                    isinstance(n, nodes.Concatenate)
                    and sequence + 1 > self.settings["max_sequence"]
                )
            ):
                continue
            logits[i] = np.log(by_type[type(n)] * self.binding_prob[i])
        return logits


@dataclass
class Hole:
    parent: nodes.BaseNode
    slot: int
    depth: int
    sequence: int


class Construction:
    def __init__(self, grammar):
        self.grammar = grammar
        self.root = nodes.Program()
        self.holes = [Hole(self.root, 0, self.root.node_depth, 1)]
        self.tokens = len(grammar.dsl.parse_node_to_str(self.root).split())

    def log_prior(self):
        hole = self.holes[-1]
        return self.grammar.log_prior(
            type(hole.parent), hole.slot, hole.depth, hole.sequence, self.tokens
        )

    def extend(self, index):
        hole = self.holes.pop()
        # Upstream nodes own their (mutable) child list and interpreter state.
        node = copy.deepcopy(self.grammar.templates[index])
        node.parent = hole.parent
        hole.parent.children[hole.slot] = node
        self.tokens += self.grammar.cost[index]
        depth = hole.depth + node.node_depth
        sequence = hole.sequence + 1 if isinstance(node, nodes.Concatenate) else 1
        for slot in reversed(range(node.get_number_children())):
            self.holes.append(Hole(node, slot, depth, sequence))
