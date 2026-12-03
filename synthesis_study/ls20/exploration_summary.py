"""Audit execution logs and evaluate final world models on shared archived traces."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import random
from statistics import mean, median

from ..upstream import release
from .environment import make_dsl
from .exploration import BASELINE, DEST, FAMILIES, METHODS, WARMUP, choose
from .exploration_model import Ensemble, Rollout


def read_events(root, method, seed):
    with gzip.open(root / "runs" / f"{method}_{seed}.jsonl.gz", "rt") as file:
        return [json.loads(line) for line in file]


def audit(events, row):
    assert len(events) == row["executions"] == (row["first"] or row["cap"])
    assert sum(e["success"] for e in events) == int(row["first"] is not None)
    assert events[-1]["success"] == (row["first"] is not None)
    ties = random.Random(row["seed"] + 101)
    routes = set()
    transitions = set()
    differed = 0
    actions = imagined = steps = 0
    for i, event in enumerate(events):
        assert event["execution"] == i + 1
        trace = event["trace"]
        assert len(trace) <= 100 and (not trace or trace[0][0] == 0)
        assert all(a[2] == b[0] and not a[4] for a, b in zip(trace, trace[1:]))
        assert event["success"] == any(t[3] == 1.0 for t in trace)
        actions += len(trace)
        routes.add(tuple(t[1] for t in trace))
        transitions.update((t[0], t[1], t[2]) for t in trace)
        scores = event["imagined_scores"]
        lengths = event["imagined_lengths"]
        assert len(scores) == len(lengths) == 2 * FAMILIES
        assert all(0 <= k <= row["horizon"] for k in lengths)
        steps += sum(lengths)
        imagined += len(scores)
        criterion = lengths if row["method"] == "length" else scores
        if i < WARMUP or row["method"] == "random":
            criterion = [0.0] * len(scores)
        other = random.Random()
        other.setstate(ties.getstate())
        unranked = choose([0.0] * len(scores), other)
        assert event["choice"] == choose(criterion, ties)
        differed += unranked != event["choice"]
    assert (actions, imagined, steps) == (
        row["actions"],
        row["imagined"],
        row["imagined_steps"],
    )
    row.update(
        distinct_sequences=len(routes),
        distinct_transitions=len(transitions),
        changed_choices=differed,
    )


def prediction_check(events, probes, seed, size=5, history_length=2):
    model = Ensemble(seed + 907, size, history_length)
    for event in events:
        model.learn(event["trace"])
    correct = steps = five_correct = five_total = 0
    for program, trace in probes:
        history = ()
        for before, action, after, _, _ in trace:
            predicted, _ = model.predict(history, before, action)
            correct += predicted[0] == after
            steps += 1
            history = (history + ((before, action),))[-history_length:]
        if len(trace) >= 5:
            env = Rollout(model, 5)
            imagined = []
            for node in program.run_generator(env):
                imagined.append((node.name, env.obs))
                if env.done:
                    break
            for node in program.get_all_nodes():
                node.reset_state()
            five_total += 1
            five_correct += imagined == [(t[1], t[2]) for t in trace[:5]]
    return dict(
        context_entries=sum(len(member.tables) for member in model.members),
        probe_programs=len(probes),
        probe_steps=steps,
        probe_correct=correct,
        five_total=five_total,
        five_correct=five_correct,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    with release(args.upstream):
        dsl = make_dsl()
        for seed in range(10):
            runs = {m: read_events(DEST, m, seed) for m in METHODS}
            first = runs["random"][:WARMUP]
            assert all(events[:WARMUP] == first for events in runs.values())
            used = {e["program"] for events in runs.values() for e in events}
            probes = []
            for e in read_events(BASELINE, "grammar_prior", seed):
                if e["program"] not in used and e["trace"]:
                    used.add(e["program"])
                    probes.append((dsl.parse_str_to_node(e["program"]), e["trace"]))
            for m, events in runs.items():
                meta = DEST / "runs" / f"{m}_{seed}.json"
                row = json.loads(meta.read_text())
                assert (row["method"], row["seed"], row["cap"], row["horizon"]) == (
                    m,
                    seed,
                    512,
                    25,
                )
                audit(events, row)
                row.update(prediction_check(events, probes, seed))
                rows.append(row)
    path = DEST / "per_seed.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        totals = {
            key: sum(r[key] for r in group)
            for key in (
                "executions",
                "actions",
                "updates",
                "imagined",
                "imagined_steps",
                "changed_choices",
                "probe_correct",
                "probe_steps",
                "five_correct",
                "five_total",
            )
        }
        averages = {
            key: mean(r[key] for r in group)
            for key in ("distinct_sequences", "distinct_transitions")
        }
        print(
            method,
            [r["first"] for r in group],
            totals,
            averages,
            "median seconds",
            median(r["seconds"] for r in group),
        )


if __name__ == "__main__":
    main()
