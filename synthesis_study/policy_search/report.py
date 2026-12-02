"""Audit the completed search records and compare paired seeds at fixed execution counts."""

import csv
import gzip
import json
import math
from statistics import median

from synthesis_study.report import wilson
from .study import CONFIG, OUTPUT, save


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def audit(row):
    path = OUTPUT / "runs" / f"{row['method']}_{row['seed']}.jsonl.gz"
    seen = set()
    best = -math.inf
    first = None
    initial = []
    count = 0
    last_updates = 0
    with gzip.open(path, "rt") as f:
        for count, line in enumerate(f, 1):
            event = json.loads(line)
            rewards = event["returns"]
            assert (
                first is None and len(rewards) == 4 and set(rewards) <= {-1.0, 0.0, 1.0}
            )
            assert rewards[2] == rewards[3] and event["execution"] == 4 * count
            assert last_updates <= event["updates"] <= int(row["updates"])
            assert len(event["program"].split()) <= CONFIG["max_tokens"]
            best = max(best, sum(rewards) / 4)
            if all(r == 1 for r in rewards):
                first = 4 * count
            if count <= CONFIG["batch_programs"]:
                assert event["updates"] == 0
                initial.append((event["program"], rewards))
            seen.add(event["program"])
            last_updates = event["updates"]
    assert count == int(row["programs"]) and count * 4 == int(row["real"])
    assert count - len(seen) == int(row["repeat_programs"]) and best == float(
        row["best_return"]
    )
    assert first == (int(row["first"]) if row["first"] else None)
    assert first or float(row["wall_seconds"]) >= CONFIG["seconds"] - 1e-6
    return initial


def summary(rows, method):
    solves = [int(r["first"]) for r in rows if r["first"]]
    unfinished = [int(r["real"]) for r in rows if not r["first"]]
    # A censored run's first solution must follow its last completed four-start panel.
    lower = median(solves + [x + 4 for x in unfinished])
    upper = median(solves + [math.inf] * len(unfinished))
    return dict(
        method=method,
        seeds=len(rows),
        solved=len(solves),
        median_first=upper if lower == upper else None,
        actual_executions=sum(int(r["real"]) for r in rows),
        median_wall_seconds=median(float(r["wall_seconds"]) for r in rows),
        median_updates=median(int(r["updates"]) for r in rows)
        if "updates" in rows[0]
        else None,
    )


def main():
    rows = [r for i in range(4) for r in read(OUTPUT / f"worker_{i}.csv")]
    expected = {(m, s) for m in CONFIG["methods"] for s in CONFIG["seeds"]}
    assert (
        len(rows) == len(expected)
        and {(r["method"], int(r["seed"])) for r in rows} == expected
    )
    prefixes = {}
    for r in rows:
        programs = audit(r)
        seed = int(r["seed"])
        assert programs == prefixes.setdefault(seed, programs)
    rows.sort(key=lambda r: (CONFIG["methods"].index(r["method"]), int(r["seed"])))
    save(rows, OUTPUT / "per_seed.csv")
    historical = read(OUTPUT.parent / "synthesis_timed/StairClimberSparse.csv")
    summaries = []
    curves = []
    for m in [*CONFIG["methods"], "published_hc", "model_partial"]:
        group = [r for r in [*rows, *historical] if r["method"] == m]
        assert len(group) == 10
        summaries.append(summary(group, m))
        for k in CONFIG["checkpoints"]:
            successes = sum(bool(r["first"]) and int(r["first"]) <= k for r in group)
            unknown = sum(not r["first"] and int(r["real"]) < k for r in group)
            lo, hi = wilson(successes, len(group)) if not unknown else (None, None)
            curves.append(
                dict(
                    method=m,
                    executions=k,
                    solved=successes,
                    seeds=len(group),
                    unknown=unknown,
                    wilson95_low=lo,
                    wilson95_high=hi,
                )
            )
    save(summaries, OUTPUT / "summary.csv")
    save(curves, OUTPUT / "success_by_budget.csv")
    figure(rows)
    print(
        f"Audited {len(rows)} new runs and {sum(int(r['real']) for r in rows):,} actual executions."
    )
    print("All four methods generated identical initial batches on each paired seed.")


def figure(rows):
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7.3, 3.8), layout="constrained")
    horizon = max(CONFIG["checkpoints"])
    for method, label in zip(
        CONFIG["methods"], ["Frozen policy", "REINFORCE", "A2C", "PPO"], strict=True
    ):
        group = [r for r in rows if r["method"] == method]
        successes = sorted(
            int(r["first"]) for r in group if r["first"] and int(r["first"]) <= horizon
        )
        assert all(r["first"] or int(r["real"]) >= horizon for r in group)
        ax.step(
            [0, *successes, horizon],
            [0, *range(1, len(successes) + 1), len(successes)],
            where="post",
            label=label,
            linewidth=2,
        )
    ax.set(
        xlim=(0, horizon),
        ylim=(-0.15, 10.15),
        yticks=range(0, 11, 2),
        xlabel="Actual Karel executions",
        ylabel="Seeds solved (out of 10)",
        title="First solutions on the fixed Karel staircase",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(OUTPUT / "comparison.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
