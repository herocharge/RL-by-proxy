"""Independent positive control. No constructor imports this module or its program."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import Task, load_game, make_dsl


CONTROL = (
    "DEF run m( REPEAT R=4 r( action1 r) REPEAT R=3 r( action3 r) action2 "
    "action1 REPEAT R=3 r( action4 r) REPEAT R=3 r( action1 r) m)"
)
REPLAY = "https://arcprize.org/replay/d5ad9777-6ff7-46df-a12f-03aa518f47c1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    with release(args.upstream):
        from pinned_karel_hc.stochastic_hill_climbing2 import (
            get_max_depth,
            get_max_sequence,
        )
        from ..policy_search.grammar import Construction, Grammar

        dsl = make_dsl()
        program = dsl.parse_str_to_node(CONTROL)
        assert dsl.parse_node_to_str(program) == CONTROL
        depth, sequence = get_max_depth(program), get_max_sequence(program)
        assert depth <= CONFIG["max_depth"] and sequence <= CONFIG["max_sequence"]
        assert len(CONTROL.split()) <= CONFIG["max_tokens"]
        grammar = Grammar(dsl, CONFIG)
        construction = Construction(grammar)
        for node in program.get_all_nodes()[1:]:
            # Get the production token (without its filled children).
            index = next(
                i
                for i, template in enumerate(grammar.templates)
                if type(template) is type(node)
                and template.name == node.name
                and template.value == node.value
            )
            assert np.isfinite(construction.log_prior()[index])
            construction.extend(index)
        assert (
            not construction.holes
            and dsl.parse_node_to_str(construction.root) == CONTROL
        )
        task = Task(load_game(args.source), dsl)
        assert task.evaluate_program(program) == 1
        event = task.events[0]
        print(
            json.dumps(
                dict(
                    reference=REPLAY,
                    program=CONTROL,
                    depth=depth,
                    sequence=sequence,
                    tokens=len(CONTROL.split()),
                    actions=len(event["trace"]),
                    success=event["success"],
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
