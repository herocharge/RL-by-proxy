"""Recover historical search choices using only public transitions and official rewards."""

import argparse
from collections import Counter
from copy import deepcopy
import gzip
from itertools import islice, pairwise
import json
import math
from pathlib import Path

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import make_dsl


def public_keys(trace):
    # Use a different bijective labeling of sensor masks and actions. This also
    # checks that the bonus depends only on equality of these public symbols.
    def bits(mask):
        return ((mask << 7) | (mask >> 9)) & 0xFFFF

    observations = [(bits(t[0]), "abcd"[int(t[1][-1]) % 4]) for t in trace]
    history = [None, *observations]
    return {
        (history[i], pair, bits(trace[i][2])) for i, pair in enumerate(observations)
    }


def audit(folder):
    from ..policy_search import learner
    from ..policy_search.grammar import Grammar
    from .cold_start_grammar import CyclicGrammar

    meta = json.loads((folder / "summary.json").read_text())
    torch.manual_seed(meta["seed"])
    draws = torch.Generator().manual_seed(meta["seed"])
    dsl = make_dsl()
    grammar = (CyclicGrammar if meta["arm"] == "cyclic" else Grammar)(dsl, CONFIG)
    actor = learner.ActorCritic(len(grammar.templates), CONFIG)
    prior = deepcopy(actor)
    optimizer = torch.optim.Adam(actor.parameters(), lr=CONFIG["learning_rate"])
    counts = Counter()
    totals = Counter()
    reasons = Counter()
    longest_visit = best_execution = first_entry = first_clear = None
    winning_trace = None
    max_tokens = max_depth = updates = 0

    with gzip.open(folder / "runs.jsonl.gz", "rt") as stream:
        rows = map(json.loads, stream)
        while totals["executions"] < meta["executions"]:
            live = learner.sample(actor, grammar, 28, draws)
            frozen = learner.sample(prior, grammar, 4, draws)
            records = list(islice(rows, 32))
            assert records
            pending = Counter()
            scores = []
            for pos, event in enumerate(records):
                execution = totals["executions"] + 1
                program = (live.programs + frozen.programs)[pos]
                assert dsl.parse_node_to_str(program) == event["program"]
                assert (event["execution"], event["updates"], event["source"]) == (
                    execution,
                    updates,
                    "actor" if pos < 28 else "frozen",
                )
                if meta["arm"] == "cyclic":
                    from prog_policies.base import dsl_nodes as n

                    body = program.children[0]
                    assert isinstance(body, n.Repeat)
                    assert body.children[0].value == max(dsl.const_int_probs)
                    assert isinstance(body.children[1], n.Concatenate)
                    assert isinstance(body.children[1].children[0], n.Action)
                max_tokens = max(max_tokens, len(event["program"].split()))
                max_depth = max(max_depth, program.get_depth())
                trace = event["trace"]
                assert not trace or trace[0][0] == 0
                assert all(a[2] == b[0] and not a[4] for a, b in pairwise(trace))
                assert all(t[3] in (0, 1) for t in trace)
                jumps = [i for i, t in enumerate(trace, 1) if t[3]]
                assert len(jumps) == event["official_return"] and event["success"] == (
                    len(jumps) == 2
                )
                keys = public_keys(trace)
                weight = math.fsum((1 + counts[key]) ** -0.5 for key in keys)
                bonus = (weight / (4 + weight)) / 2
                assert math.isclose(bonus, event["exploration_bonus"], abs_tol=1e-12)
                if pos < 28:
                    scores.append(len(jumps) + bonus)
                pending.update(keys)
                totals["executions"] += 1
                totals["real_actions"] += len(trace)
                totals["short_programs"] += len(trace) <= 1
                reasons[event["stop_reason"]] += 1
                if jumps:
                    first_entry = first_entry or execution
                    after = len(trace) - jumps[0]
                    totals["entries"] += 1
                    totals["level_two_actions"] += after
                    totals["visits_past_66"] += after > 66
                    if longest_visit is None or after > longest_visit:
                        longest_visit, best_execution = after, execution
                if event["success"]:
                    assert (
                        execution == meta["executions"]
                        and event["stop_reason"] == "success"
                    )
                    first_clear, winning_trace = execution, event
            counts.update(pending)
            if updates < meta["updates"]:
                assert len(scores) == 28
                returns = torch.tensor(scores, dtype=torch.float32)
                weights = returns - (returns.sum() - returns) / (len(returns) - 1)
                learner.update(
                    actor,
                    optimizer,
                    live,
                    weights[:, None].expand_as(live.old_value),
                    None,
                    "reinforce",
                    CONFIG,
                )
                updates += 1
        assert next(rows, None) is None
    assert (first_entry, first_clear, updates, len(counts), totals["real_actions"]) == (
        meta["first_entry"],
        meta["first_clear"],
        meta["updates"],
        meta["distinct_transition_keys"],
        meta["real_actions"],
    )
    assert (max_tokens <= CONFIG["max_tokens"]) and (max_depth <= CONFIG["max_depth"])
    assert (first_clear is not None) == meta["confirmed"]
    assert meta["verification_executions"] == int(first_clear is not None)
    if winning_trace is not None:
        replay = json.loads((folder / "verification.json").read_text())
        assert replay["success"] and replay["trace"] == winning_trace["trace"]
        assert replay["program"] == winning_trace["program"]
    result = dict(
        totals,
        max_tokens=max_tokens,
        max_depth=max_depth,
        stop_reasons=dict(reasons),
        first_entry=first_entry,
        first_clear=first_clear,
        longest_level_two_visit=longest_visit,
        longest_visit_execution=best_execution,
        new_environment_executions=0,
    )
    (folder / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--upstream", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with release(args.upstream):
        audit(args.folder)
