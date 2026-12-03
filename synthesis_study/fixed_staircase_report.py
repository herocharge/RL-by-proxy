"""Audit the single-instance logs and summarize time to first verified success."""

import argparse
import gzip
import hashlib
import json
import math
from statistics import median

from .fixed_staircase import BOARDS, METHODS, save_rows
from .policy_search.study import CONFIG
from .report import read, wilson


def audit(row, board):
    method, seed = row["method"], int(row["seed"])
    assert row["task"] == board.task
    assert int(row["task_seed"]) == board.seed and row["board_sha256"] == board.sha256
    first = None
    best = -math.inf
    initial = []
    distinct = set()
    sequence = hashlib.sha256()
    with gzip.open(
        board.destination / "runs" / f"{method}_{seed}.jsonl.gz", "rt"
    ) as handle:
        for count, line in enumerate(handle, 1):
            event = json.loads(line)
            assert event["execution"] == count and first is None
            if "episodes" in event:
                (episode,) = event["episodes"]
                assert episode["start"] == board.seed
                reward = episode["reward"]
                assert (
                    sum(step[3] for step in episode["trace"])
                    == reward
                    == event["mean_return"]
                )
            else:
                (reward,) = event["returns"]
                if count <= CONFIG["batch_programs"]:
                    assert event["updates"] == 0
                    initial.append((event["program"], reward))
            distinct.add(event["program"])
            sequence.update(event["program"].encode() + b"\n")
            assert reward in ((0, 1) if board.task == "MazeSparse" else (-1, 0, 1))
            best = max(best, reward)
            if reward == 1:
                first = count
    assert count == int(row["real"]) == int(row["programs"])
    assert first == (int(row["first"]) if row["first"] else None)
    assert best == float(row["best_return"])
    assert first or float(row["wall_seconds"]) >= CONFIG["seconds"] - 1e-6
    return initial, count - len(distinct), sequence.digest()


def paired_comparisons(rows, digests):
    by_seed = {(r["method"], r["seed"]): r for r in rows}
    for method, control in (
        ("model_complete", "published_hc"),
        ("model_partial", "published_hc"),
        ("reinforce", "grammar_prior"),
        ("a2c", "grammar_prior"),
        ("ppo", "grammar_prior"),
        ("a2c", "reinforce"),
    ):
        counts = dict(earlier=0, tied=0, later=0, unknown=0, same_program_sequence=0)
        for seed in CONFIG["seeds"]:
            key, ref = (method, str(seed)), (control, str(seed))
            a, b = by_seed[key], by_seed[ref]
            if digests[key] == digests[ref]:
                counts["same_program_sequence"] += 1
            if a["first"] and b["first"] and int(a["first"]) == int(b["first"]):
                counts["tied"] += 1
            elif a["first"] and int(a["first"]) <= int(b["real"]):
                counts["earlier"] += 1
            elif b["first"] and int(b["first"]) <= int(a["real"]):
                counts["later"] += 1
            else:
                counts["unknown"] += 1
        yield dict(method=method, control=control, **counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", choices=BOARDS, default="stairs")
    board = BOARDS[parser.parse_args().board]
    dest = board.destination
    rows = read(dest / "per_seed.csv")
    expected = {(m, s) for m in METHODS for s in CONFIG["seeds"]}
    assert (
        len(rows) == len(expected)
        and {(r["method"], int(r["seed"])) for r in rows} == expected
    )
    prefixes = {}
    thresholds = CONFIG["checkpoints"]
    curves, summaries = [], []
    repeats, digests = {}, {}
    for r in rows:
        start, repeated, sequence = audit(r, board)
        if start:
            assert prefixes.setdefault(r["seed"], start) == start
        repeats[r["method"], r["seed"]] = repeated
        digests[r["method"], r["seed"]] = sequence
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        hits = [int(r["first"]) for r in group if r["first"]]
        unfinished = [int(r["real"]) for r in group if not r["first"]]
        lo = median(hits + [v + 1 for v in unfinished])
        hi = median(hits + [math.inf] * len(unfinished))
        summaries.append(
            dict(
                method=method,
                seeds=len(group),
                successes=len(hits),
                median_first=lo if lo == hi else None,
                median_wall_seconds=median(float(r["wall_seconds"]) for r in group),
                median_best_return=median(float(r["best_return"]) for r in group),
                real_executions=sum(int(r["real"]) for r in group),
                repeated_executions=sum(repeats[method, r["seed"]] for r in group),
            )
        )
        for cutoff in thresholds:
            solved = sum(h <= cutoff for h in hits)
            unknown = sum(v < cutoff for v in unfinished)
            low, high = wilson(solved, len(group)) if not unknown else (None, None)
            curves.append(
                dict(
                    method=method,
                    executions=cutoff,
                    solved=solved,
                    seeds=len(group),
                    unknown=unknown,
                    wilson95_low=low,
                    wilson95_high=high,
                )
            )
    save_rows(dest / "summary.csv", summaries)
    save_rows(dest / "success_by_budget.csv", curves)
    save_rows(dest / "paired.csv", list(paired_comparisons(rows, digests)))
    from matplotlib import pyplot as plt

    labels = [
        "Published hill climbing",
        "Hill + complete-program model",
        "Hill + partial-program model",
        "Frozen generator",
        "REINFORCE",
        "A2C",
        "PPO",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    # At a timed-out seed's last execution the outcome is still known.
    # Beyond it, a horizontal line would incorrectly imply continued failure.
    horizon = min([max(thresholds), *[int(r["real"]) for r in rows if not r["first"]]])
    series = {}
    for method, label in zip(METHODS, labels, strict=True):
        group = [r for r in rows if r["method"] == method]
        hits = tuple(
            sorted(
                int(r["first"])
                for r in group
                if r["first"] and int(r["first"]) <= horizon
            )
        )
        series.setdefault((int(method in CONFIG["methods"]), hits), []).append(label)
    for i, ((panel, hits), names) in enumerate(series.items()):
        axis = axes[panel]
        label = " / ".join(names)
        if names == labels[:3]:
            label = "Hill climbing (all three variants)"
        axis.step(
            [0, *hits, horizon],
            [0, *range(1, len(hits) + 1), len(hits)],
            where="post",
            label=label,
            linestyle=["-", "--", "-.", ":"][i % 4],
        )
    for axis in axes:
        axis.set(
            xlim=(0, horizon),
            xlabel="Actual executions",
            ylim=(-0.2, 10.3),
            yticks=range(0, 11, 2),
        )
        axis.legend(frameon=False, loc="lower right", fontsize=8)
    axes[0].set_ylabel("Optimizer seeds with a first solution (of 10)")
    fig.suptitle(board.title)
    fig.savefig(dest / "discovery.pdf")
    plt.close(fig)
    print(
        f"Audited {len(rows)} searches and {sum(r['real_executions'] for r in summaries):,} executions."
    )


if __name__ == "__main__":
    main()
