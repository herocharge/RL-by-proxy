"""Summarize LS20 search budgets and independently verify any two-level solutions."""

import argparse
from collections import Counter
import json
from pathlib import Path

from ..upstream import release
from .environment import HORIZON, Task, load_game, make_dsl
from .level_two import CAP, METHODS
from .level_two_scale import BUDGETS, DEST, ORIGINAL
from .level_two_summary import analyze, read
from .trace_diagnosis import write_csv


CHECKPOINTS = (CAP, 4096, 6144, 8192)


def checkpoints(path, final):
    seen = set()
    runs = []
    counts = Counter()
    first_entry = first_win = None
    for i, event in enumerate(read(path), 1):
        trace = event["trace"]
        counts["executions"] += 1
        counts["actions"] += len(trace)
        if "imagined_scores" in event:
            counts["imagined"] += len(event["imagined_scores"])
        jumps = [k for k, t in enumerate(trace, 1) if t[3]]
        if "imagined_rewards" in event:
            positive = event["imagined_rewards"][event["choice"]] > 0
            counts["positive_forecasts"] += positive
            counts["positive_forecasts_with_reward_by_25"] += (
                positive and bool(jumps) and jumps[0] <= 25
            )
        if jumps:
            first_entry = first_entry or i
            counts["entries"] += 1
            counts["entries_after_25"] += jumps[0] > 25
            counts["entries_ending_at_100_actions"] += len(trace) == HORIZON
            suffix = tuple(t[1] for t in trace[jumps[0] :])
            if suffix:
                seen.add(suffix)
                counts["executions_acting_in_level2"] += 1
                counts["level2_actions"] += len(suffix)
        if event["success"]:
            first_win = i
        if i in CHECKPOINTS or first_win:
            budgets = [b for b in CHECKPOINTS if b == i or (first_win and i < b)]
            for b in budgets:
                runs.append(
                    dict(
                        method=final["method"],
                        seed=final["seed"],
                        budget=b,
                        first_entry=first_entry,
                        first_success=first_win,
                        distinct_level2_action_sequences=len(seen),
                        positive_forecasts=counts["positive_forecasts"]
                        if "imagined_rewards" in event
                        else None,
                        positive_forecasts_with_reward_by_25=counts[
                            "positive_forecasts_with_reward_by_25"
                        ]
                        if "imagined_rewards" in event
                        else None,
                        **{
                            k: counts[k]
                            for k in (
                                "executions",
                                "actions",
                                "entries",
                                "entries_after_25",
                                "entries_ending_at_100_actions",
                                "executions_acting_in_level2",
                                "level2_actions",
                                "imagined",
                            )
                        },
                    )
                )
    assert [r["budget"] for r in runs] == list(CHECKPOINTS)
    for k in (
        "executions",
        "actions",
        "entries",
        "executions_acting_in_level2",
        "level2_actions",
        "imagined",
        "first_entry",
        "first_success",
    ):
        assert runs[-1][k] == final[k]
    assert runs[-1]["positive_forecasts"] == final["positive_predicted_chosen"]
    return runs


def summarize():
    by_seed, accounting, winners = [], [], []
    final_root = DEST / str(BUDGETS[-1])
    for method in METHODS:
        for seed in range(10):
            name = f"{method}_{seed}"
            final, win = analyze(method, seed, final_root)
            winners.extend(win)
            by_seed.extend(checkpoints(final_root / "runs" / f"{name}.jsonl.gz", final))
            base = json.loads((ORIGINAL / "runs" / f"{name}.json").read_text())
            n = base["executions"]
            new_seconds = 0
            for cap in BUDGETS:
                meta = json.loads(
                    (DEST / str(cap) / "runs" / f"{name}.json").read_text()
                )
                assert meta["previously_executed"] == n and meta["cap"] == cap
                n += meta["new_real_executions"]
                assert n == meta["executions"]
                new_seconds += meta["seconds"]
            assert n == final["executions"]
            accounting.append(
                dict(
                    method=method,
                    seed=seed,
                    original_executions=base["executions"],
                    new_executions=n - base["executions"],
                    total_executions=n,
                    extension_seconds=round(new_seconds, 3),
                    best_return=final["best_return"],
                    first_success=final["first_success"],
                )
            )
    groups = []
    for method in METHODS:
        for b in CHECKPOINTS:
            g = [r for r in by_seed if r["method"] == method and r["budget"] == b]
            groups.append(
                dict(
                    method=method,
                    budget=b,
                    seeds=len(g),
                    seeds_entering=sum(r["first_entry"] is not None for r in g),
                    seeds_solving=sum(r["first_success"] is not None for r in g),
                    positive_forecasts=sum(r["positive_forecasts"] for r in g)
                    if method != "a2c"
                    else None,
                    positive_forecasts_with_reward_by_25=sum(
                        r["positive_forecasts_with_reward_by_25"] for r in g
                    )
                    if method != "a2c"
                    else None,
                    **{
                        k: sum(r[k] for r in g)
                        for k in (
                            "executions",
                            "entries",
                            "entries_after_25",
                            "entries_ending_at_100_actions",
                            "executions_acting_in_level2",
                            "level2_actions",
                            "distinct_level2_action_sequences",
                            "actions",
                            "imagined",
                        )
                    },
                )
            )
    write_csv(DEST / "per_seed.csv", by_seed)
    write_csv(DEST / "comparison.csv", groups)
    write_csv(DEST / "accounting.csv", accounting)
    return winners


def verify(winners, source, upstream):
    if winners:
        game = load_game(source)
        with release(upstream):
            dsl = make_dsl()
            for w in winners:
                task = Task(game, dsl, target_level=2)
                assert task.evaluate_program(dsl.parse_str_to_node(w["program"])) == 2
                event = task.events[0]
                assert event["success"] and w["jumps"] == [
                    i for i, t in enumerate(event["trace"], 1) if t[3]
                ]
                w.update(
                    verification_executions=1, verification_actions=len(event["trace"])
                )
    (DEST / "verified_winners.json").write_text(json.dumps(winners, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    verify(summarize(), args.source, args.upstream)
