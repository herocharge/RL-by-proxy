"""Audit real executions and compare all arms at a common search budget."""

import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import random
from statistics import median

from ..report import wilson
from .environment import Task, load_game, make_dsl
from ..upstream import release
from .exploration import choose
from .level_two_summary import read
from .proposal_ablation import DEST, NEURAL_REPLAY_WINDOWS, VARIANTS
from .trace_diagnosis import write_csv
from .world_model_curve import transitions


def compare_previous_control(root, executions):
    previous = root.parent / "ls20_level_two_timed" / "disagreement4_4_600s.jsonl.gz"
    if not previous.exists():
        return
    fields = (
        "program",
        "choice",
        "trace",
        "imagined_scores",
        "imagined_rewards",
        "imagined_lengths",
    )
    for i, (a, b) in enumerate(
        zip(
            read(root / "runs" / "control_4.jsonl.gz"),
            islice(read(previous), executions),
            strict=True,
        ),
        1,
    ):
        assert all(a[k] == b[k] for k in fields), i
    assert i == executions
    (root / "previous_control_check.json").write_text(
        json.dumps(
            dict(
                seed=4,
                matched_executions=i,
                fields=fields,
                additional_game_executions=0,
            ),
            indent=2,
        )
        + "\n"
    )


def first_entry_evidence(root, seed):
    seen = set()
    paths = []
    for event in read(root / "runs" / f"control_{seed}.jsonl.gz"):
        trace = event["trace"]
        actions = bytes(int(t[1][-1]) for t in trace)
        keys = [k for k, _, _ in transitions(trace, 4)]
        jump = next((j for j, t in enumerate(trace, 1) if t[3]), None)
        if jump is not None:
            # Longest common prefix with an earlier execution from reset.
            def overlap(earlier):
                limit = min(jump, len(earlier))
                return next(
                    (i for i in range(limit) if actions[i] != earlier[i]), limit
                )

            return dict(
                seed=seed,
                execution=event["execution"],
                first_reward_action=jump,
                earlier_start_prefix=max(map(overlap, paths), default=0),
                steps_with_familiar_inputs=sum(k in seen for k in keys[:jump]),
                predicted_return=event["imagined_rewards"][event["choice"]],
            )
        seen.update(keys)
        paths.append(actions)
    return dict(
        seed=seed,
        execution=None,
        first_reward_action=None,
        earlier_start_prefix=None,
        steps_with_familiar_inputs=None,
        predicted_return=None,
    )


def imitation_followup(root, seed):
    streams = [
        read(root / "runs" / f"{arm}_{seed}.jsonl.gz")
        for arm in ("control", "rewarded_programs")
    ]
    first = None
    counts = [Counter(), Counter()]
    paths = [set(), set()]
    for i, (a, b) in enumerate(zip(*streams), 1):
        if first is None:
            if "deadline" in (a["stop_reason"], b["stop_reason"]):
                break
            assert all(
                a[k] == b[k] for k in ("program", "trace", "choice", "imagined_scores")
            ), (seed, i)
            if any(t[3] for t in a["trace"]):
                first = i
            continue
        for event, c, seen in zip((a, b), counts, paths, strict=True):
            c["executions"] += 1
            jump = next((j for j, t in enumerate(event["trace"], 1) if t[3]), None)
            if jump:
                c["entries"] += 1
                suffix = tuple(t[1] for t in event["trace"][jump:])
                if suffix:
                    seen.add(suffix)
        if i == first + 512:
            break
    return dict(
        seed=seed,
        first_entry=first,
        matched_subsequent_executions=counts[0]["executions"],
        control_entries=counts[0]["entries"],
        imitation_entries=counts[1]["entries"],
        control_distinct_sequences=len(paths[0]),
        imitation_distinct_sequences=len(paths[1]),
    )


def inspect(meta, root, common, table_budget):
    name, seed, n = meta["variant"], meta["seed"], meta["executions"]
    rng = random.Random(seed + 101)
    replay_rng = random.Random(seed + 43349)
    totals = Counter()
    programs = set()
    entries = set()
    paths = set()
    counts = []
    first_entry = first_clear = None
    winner = None
    checkpoints = sorted(
        {b for b in (512, 1024, 2048, 3072, 4096, common, table_budget, n) if b <= n}
    )
    holds = []
    for i, e in enumerate(read(root / "runs" / f"{name}_{seed}.jsonl.gz"), 1):
        assert i == e["execution"] and not first_clear
        trace = e["trace"]
        jumps = [j for j, t in enumerate(trace, 1) if t[3]]
        assert len(jumps) == int(sum(t[3] for t in trace)) and e["success"] == (
            len(jumps) == 2
        )
        scores = e["imagined_scores"]
        assert e["choice"] == choose(scores if i > 16 else [0.0] * len(scores), rng, 2)
        assert len(scores) == meta["settings"]["families"] * 2
        assert all(tr[2] == nxt[0] and not tr[-1] for tr, nxt in zip(trace, trace[1:]))
        assert not trace or trace[0][0] == 0
        replay_due = (
            name == "trace_replay" or name in NEURAL_REPLAY_WINDOWS
        ) and i % 8 == 0
        assert ("replayed_execution" in e) == replay_due
        if replay_due:
            old = e["replayed_execution"]
            window = NEURAL_REPLAY_WINDOWS.get(name)
            first_eligible = max(1, i - window) if window else 1
            assert old == replay_rng.randrange(first_eligible, i)
            totals["replays"] += 1
            totals["replay_actions"] += counts[old - 1][0]
            totals["replays_with_reward"] += counts[old - 1][1]
        counts.append((len(trace), bool(jumps)))
        programs.add(e["program"])
        totals["actions"] += len(trace)
        totals["scored_deployed_pools"] += len(scores)
        prediction = e["imagined_rewards"][e["choice"]]
        jump_within_horizon = bool(jumps and jumps[0] <= meta["horizon"])
        totals["positive_forecasts"] += prediction > 0
        totals["entries_within_horizon"] += jump_within_horizon
        totals["correct_positive_forecasts"] += prediction > 0 and jump_within_horizon
        if jumps:
            first_entry = first_entry or i
            totals["entries"] += 1
            totals["entries_ending_game_over"] += e["stop_reason"] == "game_over"
            entries.add(e["program"])
            end = jumps[1] if len(jumps) > 1 else len(trace)
            suffix = bytes(int(t[1][-1]) for t in trace[jumps[0] : end])
            totals["level2_actions"] += len(suffix)
            if suffix:
                paths.add(suffix)
        if e["success"]:
            first_clear = i
            winner = e
        if i in checkpoints or (first_clear and i < common):
            holds.append(
                dict(
                    method=name,
                    seed=seed,
                    executions=i,
                    first_entry=first_entry,
                    first_clear=first_clear,
                    best_return=2 if first_clear else int(bool(first_entry)),
                    entries=totals["entries"],
                    entries_ending_game_over=totals["entries_ending_game_over"],
                    level2_actions=totals["level2_actions"],
                    distinct_level2_sequences=len(paths),
                    distinct_first_8_level2_actions=len(
                        {p[:8] for p in paths if len(p) >= 8}
                    ),
                    unique_entry_programs=len(entries),
                    unique_programs=len(programs),
                    actions=totals["actions"],
                    replays=totals["replays"],
                    replay_actions=totals["replay_actions"],
                    replays_with_reward=totals["replays_with_reward"],
                    positive_forecasts=totals["positive_forecasts"],
                    entries_within_horizon=totals["entries_within_horizon"],
                    correct_positive_forecasts=totals["correct_positive_forecasts"],
                    elapsed_seconds=e["elapsed_seconds"],
                )
            )
    assert (
        i == n and meta["actions"] == totals["actions"] and meta["first"] == first_clear
    )
    assert (totals["entries"], totals["replays"], totals["replay_actions"]) == (
        meta["level2_entries"],
        meta.get("trace_replays", 0),
        meta.get("replayed_actions", 0),
    )
    assert meta["imagined"] >= totals["scored_deployed_pools"]
    assert all(not entry or entry <= n for entry in (first_entry, first_clear))
    full = holds[-1]
    full = dict(
        full,
        wall_seconds=meta["seconds"],
        stop="success"
        if first_clear
        else ("execution_budget" if n == meta["cap"] else "wall_time"),
        generator_params=meta["generator_parameters"],
        proposals=meta["proposed"],
        imagined=meta["imagined"],
        imagined_actions=meta["imagined_steps"],
        constructor_updates=meta["updates"],
        imitation_updates=meta.get("imitation_updates", 0),
        imitation_examples=meta.get("imitated_programs", 0),
        world_model_params=meta.get("world_model_parameters"),
        world_model_updates=meta.get("world_model_updates"),
        world_model_examples=meta.get("world_model_training_examples"),
        table_entries=meta.get("context_entries"),
    )
    at_common = next(r for r in holds if r["executions"] == min(common, n))
    return full, at_common, holds, winner


def compare(rows, control):
    wins = sum(r["first_clear"] is not None for r in rows)
    lo, hi = wilson(wins, len(rows))
    diffs = [r["entries"] - control[r["seed"]]["entries"] for r in rows]
    return dict(
        method=rows[0]["method"],
        seeds=len(rows),
        level2_clears=wins,
        ci95_low=lo,
        ci95_high=hi,
        seeds_entering=sum(r["first_entry"] is not None for r in rows),
        entries=sum(r["entries"] for r in rows),
        entries_ending_game_over=sum(r["entries_ending_game_over"] for r in rows),
        median_entries=median(r["entries"] for r in rows),
        unique_entry_programs=sum(r["unique_entry_programs"] for r in rows),
        distinct_level2_sequences=sum(r["distinct_level2_sequences"] for r in rows),
        distinct_first_8_level2_actions=sum(
            r["distinct_first_8_level2_actions"] for r in rows
        ),
        level2_actions=sum(r["level2_actions"] for r in rows),
        positive_forecasts=sum(r["positive_forecasts"] for r in rows),
        entries_within_horizon=sum(r["entries_within_horizon"] for r in rows),
        correct_positive_forecasts=sum(r["correct_positive_forecasts"] for r in rows),
        real_executions=sum(r["executions"] for r in rows),
        median_seconds=median(r["elapsed_seconds"] for r in rows),
        more_entries=sum(d > 0 for d in diffs),
        same_entries=sum(d == 0 for d in diffs),
        fewer_entries=sum(d < 0 for d in diffs),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEST)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    a = p.parse_args()
    metadata = [
        json.loads((a.root / "runs" / f"{name}_{s}.json").read_text())
        for name in a.variants
        for s in a.seeds
    ]
    common = min(
        (m["executions"] for m in metadata if m["first"] is None), default=4096
    )
    table_budget = min(
        (
            m["executions"]
            for m in metadata
            if m["first"] is None and m["variant"] != "neural_model"
        ),
        default=common,
    )
    all_rows, full_rows, matched, winners = [], [], [], []
    for m in metadata:
        full, match, holds, winner = inspect(m, a.root, common, table_budget)
        all_rows.extend(holds)
        full_rows.append(full)
        matched.append(match)
        if winner:
            winners.append((m, winner))
    ctrl = {r["seed"]: r for r in matched if r["method"] == "control"}
    summary = [
        compare([r for r in matched if r["method"] == name], ctrl)
        for name in a.variants
    ]
    write_csv(a.root / "per_seed.csv", full_rows)
    write_csv(a.root / "checkpoints.csv", all_rows)
    write_csv(a.root / "matched_per_seed.csv", matched)
    write_csv(a.root / "comparison.csv", summary)
    if "control" in a.variants and 4 in a.seeds:
        compare_previous_control(
            a.root,
            next(
                r["executions"]
                for r in full_rows
                if r["method"] == "control" and r["seed"] == 4
            ),
        )
    table_rows = [
        r
        for r in all_rows
        if r["method"] != "neural_model"
        and (
            r["executions"] == table_budget
            or (r["first_clear"] and r["executions"] < table_budget)
        )
    ]
    table_control = {r["seed"]: r for r in table_rows if r["method"] == "control"}
    write_csv(
        a.root / "comparison_table_arms.csv",
        [
            compare([r for r in table_rows if r["method"] == name], table_control)
            for name in a.variants
            if name != "neural_model"
        ],
    )
    write_csv(
        a.root / "first_entry_evidence.csv",
        [first_entry_evidence(a.root, s) for s in a.seeds],
    )
    if "rewarded_programs" in a.variants:
        write_csv(
            a.root / "after_first_reward.csv",
            [imitation_followup(a.root, s) for s in a.seeds],
        )
    validated = verify_winners(winners, a.source, a.upstream)
    (a.root / "verified_winners.json").write_text(
        json.dumps(validated, indent=2) + "\n"
    )
    print("Common execution budget:", common, "verified winners:", len(validated))
    for s in summary:
        print(s)


def verify_winners(winners, source, upstream):
    validated = []
    if winners:
        with release(upstream):
            task = Task(
                load_game(source), make_dsl(), target_level=2, action_limit=None
            )
            for m, e in winners:
                score = task.evaluate_program(task.dsl.parse_str_to_node(e["program"]))
                assert (
                    score == 2
                    and [list(t) for t in task.events[-1]["trace"]] == e["trace"]
                )
                validated.append(
                    dict(
                        method=m["variant"],
                        seed=m["seed"],
                        execution=e["execution"],
                        program=e["program"],
                        actions=len(e["trace"]),
                    )
                )
    return validated


if __name__ == "__main__":
    main()
