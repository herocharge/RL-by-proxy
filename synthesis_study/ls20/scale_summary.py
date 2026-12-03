"""Compare each imagined deployment with what happened, using only earlier real traces."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path
import random
from statistics import mean

from ..upstream import release
from .environment import make_dsl
from .exploration import METHODS, choose
from .exploration_model import Ensemble
from .scale import DEST
from .trace_diagnosis import imagined_trace, landmarks, real_trace_score, write_csv

CHECKPOINTS = (128, 256, 512, 1024, 2048)


def summarize(file, dsl):
    meta = json.loads(file.read_text())
    model = Ensemble(meta["seed"] + 907)
    counts = Counter()
    trajectory_set = set()
    first = first_key = first_corridor = None
    closest = None
    rows = []

    @lru_cache(maxsize=2048)
    def tree(prog):
        return dsl.parse_str_to_node(prog)

    with gzip.open(file.with_suffix(".jsonl.gz"), "rt") as stream:
        for i, line in enumerate(stream, 1):
            e = json.loads(line)
            assert e["execution"] == i and first is None
            t = e["trace"]
            path = e["locations"]
            assert (
                len(t) <= 100 and len(path) == len(t) + 1 and path[0] == [7, 9, False]
            )
            predicted, score = imagined_trace(tree(e["program"]), model)
            assert len(predicted) == e["imagined_lengths"][e["choice"]]
            assert abs(score - e["imagined_scores"][e["choice"]]) < 1e-10
            real = [(t0[1], t0[2]) for t0 in t[:25]]
            actions_match = [p[0] for p in predicted] == [r[0] for r in real]
            counts["exact25_truncated"] += predicted == real
            counts["action25_truncated"] += actions_match
            for k in (1, 5, 10, 25):
                if len(real) >= k:
                    counts[f"eligible{k}"] += 1
                    counts[f"correct{k}"] += predicted[:k] == real[:k]
                    counts[f"action{k}"] += [p[0] for p in predicted[:k]] == [
                        r[0] for r in real[:k]
                    ]
            actual_score = real_trace_score(t, model)
            counts["score_abs_error"] += abs(score - actual_score)
            counts["positive_score"] += score > 0
            counts["positive_pool"] += max(e["imagined_scores"]) > 0
            model.learn(t)
            trajectory_set.add(tuple(s[1] for s in t))
            flags = landmarks(path)
            counts["actions"] += len(t)
            counts["unreadable_frames"] += sum(p is None for p in path)
            counts["key"] += flags["key"]
            counts["corridor"] += flags["corridor"]
            if flags["key"]:
                closest = (
                    flags["closest"]
                    if closest is None
                    else min(closest, flags["closest"])
                )
                first_key = first_key or i
            if flags["corridor"]:
                first_corridor = first_corridor or i
            if e["success"]:
                assert t[-1][3] == 1
                first = i
            if i in CHECKPOINTS or first:
                stop_points = [c for c in CHECKPOINTS if c >= i] if first else [i]
                for checkpoint in stop_points:
                    rows.append(
                        dict(
                            method=meta["method"],
                            seed=meta["seed"],
                            budget=checkpoint,
                            executions=i,
                            first=first,
                            first_key=first_key,
                            first_corridor=first_corridor,
                            best_distance_with_key=closest,
                            distinct_sequences=len(trajectory_set),
                            **{
                                k: counts[k]
                                for k in (
                                    "actions",
                                    "unreadable_frames",
                                    "key",
                                    "corridor",
                                    "positive_score",
                                    "positive_pool",
                                    "score_abs_error",
                                    "exact25_truncated",
                                    "action25_truncated",
                                    *(
                                        f"{p}{n}"
                                        for n in (1, 5, 10, 25)
                                        for p in ("eligible", "correct", "action")
                                    ),
                                )
                            },
                        )
                    )
    assert (
        len(rows) == len(CHECKPOINTS)
        and meta["executions"] == i
        and meta["first"] == first
    )
    assert meta["actions"] == counts["actions"] and meta["cap"] == 2048
    return rows


def aggregate():
    audit = DEST / "audit"
    rows = []
    for method in METHODS:
        for seed in range(10):
            with (audit / f"{method}_{seed}.csv").open() as f:
                rows.extend(csv.DictReader(f))
    write_csv(DEST / "per_seed_checkpoints.csv", rows)
    groups = []
    for method in METHODS:
        for budget in CHECKPOINTS:
            g = [
                r for r in rows if r["method"] == method and int(r["budget"]) == budget
            ]
            totals = {
                k: sum(int(r[k]) for r in g)
                for k in (
                    "executions",
                    "actions",
                    "unreadable_frames",
                    "key",
                    "corridor",
                    "positive_pool",
                    *(
                        f"{p}{n}"
                        for n in (1, 5, 10, 25)
                        for p in ("eligible", "correct", "action")
                    ),
                )
            }
            groups.append(
                dict(
                    method=method,
                    budget=budget,
                    seeds=len(g),
                    solved=sum(bool(r["first"]) for r in g),
                    seeds_matching_key=sum(bool(r["first_key"]) for r in g),
                    seeds_in_corridor_with_key=sum(
                        bool(r["first_corridor"]) for r in g
                    ),
                    mean_distinct_sequences=mean(
                        int(r["distinct_sequences"]) for r in g
                    ),
                    **totals,
                )
            )
    write_csv(DEST / "summary.csv", groups)
    pools = []
    for seed in range(10):
        with gzip.open(DEST / "decision_audit" / f"seed_{seed}.jsonl.gz", "rt") as file:
            by_execution = {}
            for line in file:
                row = json.loads(line)
                by_execution.setdefault(row["execution"], []).append(row)
        assert len(by_execution) == 32
        for execution, candidates in by_execution.items():
            assert len(candidates) == 16
            pool = dict(seed=seed, execution=execution)
            for strategy in ("selected", "real_trace_choice", "random_choice"):
                (choice,) = [c for c in candidates if c[strategy]]
                for k in ("index", "exact", "key", "corridor", "success"):
                    pool[f"{strategy}_{k}"] = choice[k]
            for k in ("key", "corridor", "success"):
                pool[f"pool_{k}"] = any(c[k] for c in candidates)
            pools.append(pool)
    write_csv(DEST / "decision_audit.csv", pools)
    winners = []
    for path in sorted((DEST / "runs").glob("*.json")):
        meta = json.loads(path.read_text())
        if meta["first"] is None:
            continue
        ties = random.Random(meta["seed"] + 101)
        with gzip.open(path.with_suffix(".jsonl.gz"), "rt") as file:
            for line in file:
                e = json.loads(line)
                if e["success"]:
                    state = ties.getstate()
                    choices = {}
                    for name, weights in (
                        ("unranked", [0.0] * 16),
                        ("length", e["imagined_lengths"]),
                        ("disagreement", e["imagined_scores"]),
                    ):
                        ties.setstate(state)
                        choices[name + "_picks_winner"] = (
                            choose(weights, ties) == e["choice"]
                        )
                    winners.append(
                        dict(
                            method=meta["method"],
                            seed=meta["seed"],
                            execution=e["execution"],
                            real_actions=len(e["trace"]),
                            imagined_actions=e["imagined_lengths"][e["choice"]],
                            program=e["program"],
                            **choices,
                        )
                    )
                else:
                    # All three ranking rules consume the same tie-breaking permutation.
                    choose([0.0] * 16, ties)
    write_csv(DEST / "winners.csv", winners)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--aggregate", action="store_true")
    args = p.parse_args()
    audit = DEST / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    with release(args.upstream):
        dsl = make_dsl()
        for file in sorted((DEST / "runs").glob("*.json")):
            dst = audit / (file.stem + ".csv")
            if not dst.exists():
                write_csv(dst, summarize(file, dsl))
    if args.aggregate:
        aggregate()


if __name__ == "__main__":
    main()
