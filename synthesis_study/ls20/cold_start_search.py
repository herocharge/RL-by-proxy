"""On-policy DSL search using official return and public transition counts."""

import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import Task, load_game, make_dsl
from .timed_level_two import TraceWriter


def transition_keys(trace):
    previous = None
    keys = set()
    for before, action, after, _, _ in trace:
        keys.add((previous, before, action, after))
        previous = (before, action)
    return keys


def bonus_for(keys, counts):
    novelty = math.fsum(1 / math.sqrt(1 + counts[k]) for k in keys)
    return 0.5 * novelty / (4 + novelty)


def search(game, args, output):
    from ..policy_search import learner
    from ..policy_search.grammar import Grammar
    from .cold_start_grammar import CyclicGrammar

    torch.manual_seed(args.seed)
    draws = torch.Generator().manual_seed(args.seed)
    dsl = make_dsl()
    grammar = (CyclicGrammar if args.arm == "cyclic" else Grammar)(dsl, CONFIG)
    actor = learner.ActorCritic(len(grammar.templates), CONFIG)
    prior = deepcopy(actor)
    optimizer = torch.optim.Adam(actor.parameters(), lr=CONFIG["learning_rate"])
    task = Task(game, dsl, target_level=2, action_limit=None)
    counts = Counter()
    official_histogram = Counter()
    total = actions = updates = 0
    first_entry = success = None
    confirmed = False
    started = time.perf_counter()
    task.deadline = started + args.seconds

    with (
        (output / "runs.jsonl.gz").open("xb") as archive,
        (output / "entries.csv").open("x") as entries,
    ):
        writer = TraceWriter(archive, entries)
        while (
            total < args.executions
            and time.perf_counter() < task.deadline
            and success is None
        ):
            batch = learner.sample(actor, grammar, 28, draws)
            frozen = learner.sample(prior, grammar, 4, draws)
            pending = Counter()
            scores = []
            for index, program in enumerate(batch.programs + frozen.programs):
                if total >= args.executions or time.perf_counter() >= task.deadline:
                    break
                reward = task.evaluate_program(program)
                event = task.events.pop()
                total += 1
                trace = event["trace"]
                assert sum(t[3] for t in trace) == reward
                assert event["success"] == (reward == 2)
                keys = transition_keys(trace)
                bonus = bonus_for(keys, counts)
                if index < 28:
                    scores.append(reward + bonus)
                pending.update(keys)
                actions += len(trace)
                official_histogram[int(reward)] += 1
                if reward and first_entry is None:
                    first_entry = total
                event.update(
                    execution=total,
                    elapsed_seconds=time.perf_counter() - started,
                    official_return=reward,
                    exploration_bonus=bonus,
                    updates=updates,
                    source="actor" if index < 28 else "frozen",
                )
                writer.write(event)
                if event["success"]:
                    success = event
                    break
            counts.update(pending)
            if (
                len(scores) == 28
                and success is None
                and time.perf_counter() < task.deadline
            ):
                rewards = torch.tensor(scores, dtype=torch.float32)
                weights = rewards - (rewards.sum() - rewards) / (len(scores) - 1)
                adv = weights[:, None].expand_as(batch.old_value)
                learner.update(actor, optimizer, batch, adv, None, "reinforce", CONFIG)
                updates += 1
            if total % 1024 == 0:
                print(
                    f"{args.arm} {total} executions, {official_histogram[1]} single advances",
                    flush=True,
                )
        writer.flush()
    elapsed = time.perf_counter() - started
    if success is not None:
        verification = Task(game, dsl, target_level=2, action_limit=None)
        verification.evaluate_program(dsl.parse_str_to_node(success["program"]))
        replay = verification.events[0]
        confirmed = replay["success"] and replay["trace"] == success["trace"]
        (output / "verification.json").write_text(json.dumps(replay) + "\n")
        if not confirmed:
            raise AssertionError("Success failed fresh-reset verification")

    result = dict(
        arm=args.arm,
        seed=args.seed,
        executions=total,
        real_actions=actions,
        official_returns=dict(official_histogram),
        first_entry=first_entry,
        first_clear=None if success is None else success["execution"],
        confirmed=confirmed,
        verification_executions=int(success is not None),
        verification_actions=0 if success is None else len(replay["trace"]),
        seconds=elapsed,
        max_seconds=args.seconds,
        max_executions=args.executions,
        real_action_limit=None,
        updates=updates,
        distinct_transition_keys=len(counts),
        stop_reason="success"
        if confirmed
        else ("executions" if total == args.executions else "deadline"),
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=("grammar", "cyclic"), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--executions", type=int, default=8192)
    p.add_argument("--seconds", type=int, default=900)
    args = p.parse_args()
    if min(args.executions, args.seconds) < 1:
        p.error("Budgets must be positive")
    output = args.out / f"{args.arm}_{args.seed}"
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with release(args.upstream):
        search(load_game(args.source), args, output)


if __name__ == "__main__":
    main()
