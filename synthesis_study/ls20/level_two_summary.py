"""Audit first and second rewards on single-program LS20 searches from reset."""

from collections import Counter
import gzip
import json
import random

from .exploration import WARMUP, choose
from .level_two import DEST, METHODS
from .trace_diagnosis import write_csv


def read(path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def analyze(method, seed, root=DEST):
    stem = root / "runs" / f"{method}_{seed}"
    meta = json.loads(stem.with_suffix(".json").read_text())
    assert (meta["variant"], meta["seed"]) == (method, seed)
    n = Counter()
    first_entry = first_success = None
    best = 0
    ties = random.Random(seed + 101)
    winners = []
    for i, e in enumerate(read(stem.with_suffix(".jsonl.gz")), 1):
        trace = e["trace"]
        assert e["execution"] == i and len(trace) <= 100 and first_success is None
        assert not trace or trace[0][0] == 0
        assert all(a[2] == b[0] and not a[4] for a, b in zip(trace, trace[1:]))
        assert all(t[3] in (0, 1) for t in trace)
        jumps = [k for k, t in enumerate(trace, 1) if t[3] == 1]
        assert e["success"] == (len(jumps) == 2)
        if method != "a2c":
            preds = e["imagined_rewards"]
            scores = e["imagined_scores"]
            selected = e["choice"]
            assert len(preds) == len(scores) == 16 and selected == choose(
                scores if i > WARMUP else [0] * len(scores), ties
            )
            if first_entry is None:
                assert max(preds) == 0
            if method == "reward_only":
                assert scores == preds
            if method in ("frozen_length", "learned_length"):
                assert scores == [
                    r + k / 25 for r, k in zip(preds, e["imagined_lengths"])
                ]
            n["positive_predicted_pool"] += max(preds) > 0
            n["positive_predicted_chosen"] += preds[selected] > 0
            n["entry_predicted_positive"] += bool(jumps) and preds[selected] > 0
        n["actions"] += len(trace)
        n["executions"] += 1
        if jumps:
            first_entry = first_entry or i
            n["entries"] += 1
            n["entries_within_25_actions"] += jumps[0] <= 25
            n["executions_acting_in_level2"] += len(trace) > jumps[0]
            n["level2_actions"] += len(trace) - jumps[0]
        best = max(best, len(jumps))
        if e["success"]:
            first_success = i
            winners.append(
                dict(
                    method=method,
                    seed=seed,
                    execution=i,
                    program=e["program"],
                    jumps=jumps,
                )
            )
    assert n["executions"] == meta["executions"] == (first_success or meta["cap"])
    assert first_success == meta["first"] and n["actions"] == meta["actions"]
    counts = {
        k: n[k]
        for k in (
            "executions",
            "actions",
            "entries",
            "entries_within_25_actions",
            "executions_acting_in_level2",
            "level2_actions",
        )
    }
    for k in (
        "positive_predicted_pool",
        "positive_predicted_chosen",
        "entry_predicted_positive",
    ):
        counts[k] = n[k] if method != "a2c" else None
    return dict(
        method=method,
        seed=seed,
        first_entry=first_entry,
        first_success=first_success,
        best_return=best,
        seconds=meta["seconds"],
        imagined=meta["imagined"],
        **counts,
    ), winners


def main():
    rows, summary, winners = [], [], []
    for method in METHODS:
        group = []
        for seed in range(10):
            row, win = analyze(method, seed)
            group.append(row)
            winners.extend(win)
        rows.extend(group)
        summary.append(
            dict(
                method=method,
                seeds=len(group),
                seeds_entering=sum(r["first_entry"] is not None for r in group),
                seeds_solving=sum(r["first_success"] is not None for r in group),
                best=max(r["best_return"] for r in group),
                **{
                    k: sum(r[k] for r in group) if group[0][k] is not None else None
                    for k in (
                        "executions",
                        "actions",
                        "entries",
                        "entries_within_25_actions",
                        "executions_acting_in_level2",
                        "level2_actions",
                        "imagined",
                        "positive_predicted_pool",
                        "positive_predicted_chosen",
                        "entry_predicted_positive",
                    )
                },
            )
        )
    write_csv(DEST / "per_seed.csv", rows)
    write_csv(DEST / "comparison.csv", summary)
    (DEST / "winners.json").write_text(json.dumps(winners, indent=2) + "\n")


if __name__ == "__main__":
    main()
