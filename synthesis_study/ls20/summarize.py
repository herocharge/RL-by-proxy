"""Verify per-execution LS20 records and summarize the fixed-budget comparison."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from ..karel_model import Model


def main():
    dest = Path(__file__).resolve().parents[2] / "results" / "ls20_fixed_level"
    rows = []
    # The same source program on the same initial state must produce the same trace.
    seen = {}
    streams = {}
    lengths = defaultdict(list)
    prediction_steps = predicted = correct = persistence_correct = 0
    for file in sorted((dest / "runs").glob("*.json")):
        row = json.loads(file.read_text())
        signature = hashlib.sha256()
        actions = executions = 0
        first = None
        unique = set()
        model = Model() if row["method"] == "model_complete" else None
        with gzip.open(file.with_suffix(".jsonl.gz"), "rt") as stream:
            for executions, line in enumerate(stream, 1):
                event = json.loads(line)
                program = event["program"]
                trace = event["trace"]
                if model is not None:
                    history = ()
                    for before, action, after, _, _ in trace:
                        guess = model.predict(history, before, action)
                        prediction_steps += 1
                        predicted += guess is not None
                        correct += guess is not None and guess[0] == after
                        persistence_correct += before == after
                        history = (history + ((before, action),))[-2:]
                    model.train(0, 0, trace)
                assert event["execution"] == executions and first is None
                assert event["success"] == any(t[3] == 1 for t in trace)
                assert len(trace) <= 100
                lengths[row["method"]].append(len(trace))
                if trace:
                    assert trace[0][0] == 0
                    assert all(
                        t[2] == u[0] and not t[4] for t, u in zip(trace, trace[1:])
                    )
                if event["success"]:
                    assert trace[-1][3:] == [1.0, True]
                    first = executions
                trace_hash = hashlib.sha256(json.dumps(trace).encode()).digest()
                assert seen.setdefault(program, trace_hash) == trace_hash
                signature.update(program.encode() + b"\n")
                actions += len(trace)
                unique.add(program)
        assert row["first"] == first and row["executions"] == executions == (
            first or row["cap"]
        )
        assert row["actions"] == actions and row["best_return"] == int(
            first is not None
        )
        row["distinct_programs"] = len(unique)
        rows.append(row)
        streams[row["method"], row["seed"]] = signature.digest()
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)
    assert len(groups) == 7 and len(rows) == 70
    assert all(
        {r["seed"] for r in group} == set(range(10)) for group in groups.values()
    )
    assert {r["cap"] for r in rows} == {512}
    with (dest / "per_seed.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["method"], r["seed"])))
    for method, group in sorted(groups.items()):
        identical = sum(
            streams[method, r["seed"]] == streams["published_hc", r["seed"]]
            for r in group
        )
        print(
            method,
            {
                "solves": sum(r["best_return"] for r in group),
                "executions": sum(r["executions"] for r in group),
                "actions": sum(r["actions"] for r in group),
                "median_program_actions": median(lengths[method]),
                "zero_action_programs": lengths[method].count(0),
                "median_seconds": round(median(r["seconds"] for r in group), 2),
                "imagined": sum(r["imagined"] for r in group),
                "reordered": sum(r["reordered_batches"] for r in group),
                "identical_to_hill": identical,
            },
        )
    print(
        f"Verified {sum(r['executions'] for r in rows)} executions and {len(seen)} distinct programs."
    )
    print(
        "Next sensor prediction before training on each complete-model trace:",
        dict(
            steps=prediction_steps,
            known=predicted,
            correct=correct,
            repeat_current_correct=persistence_correct,
        ),
    )


if __name__ == "__main__":
    main()
