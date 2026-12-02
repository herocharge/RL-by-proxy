"""Compare first solutions against all timeouts, and audit the old search prefixes."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from itertools import product
from math import ceil, floor, isclose, log10
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import OUT, PROTOCOL
from .timed import OUTPUT, SECONDS

KAREL = ("StairClimberSparse", "MazeSparse", "TopOff")
BOARDS = PROTOCOL["sokoban"]["boards"]
NAMES = {
    "linear_gp": "Linear GP",
    "model_beam": "Learned model + beam",
    "published_hc": "Published hill climber",
    "model_complete": "Model, complete programs",
    "model_partial": "Model, partial programs",
}
COLORS = ["#9b521c", "#006c73", "#7756a0"]
LABELS = ["Calibration", "Boxoban 0", "Boxoban 1", "Stairs", "Maze", "Top off"]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def prefix_audit(rows):
    saved = defaultdict(hashlib.sha256)
    prior_best = {}
    for phase in ("sokoban_lgp", "karel_baseline", "karel_models"):
        with gzip.open(OUT / (phase + ".jsonl.gz"), "rt") as f:
            for line in f:
                e = json.loads(line)
                key = (
                    e.get("task") or e["board"],
                    e.get("method", "linear_gp"),
                    int(e["seed"]),
                )
                saved[key].update(e["program"].encode() + b"\n")
                reward = e.get("mean_return", e.get("reward"))
                prior_best[key] = max(prior_best.get(key, float("-inf")), reward)
    prior_beam = read(OUT.parent / "sokoban_proxy/models.csv")
    for row in prior_beam:
        if row["method"] == "model_beam":
            prior_best[row["board"], "model_beam", int(row["seed"])] = float(
                row["best_return"]
            )
    checks = []
    for r in rows:
        key = (r["task"], r["method"], int(r["seed"]))
        stride = 4 if r["task"] in KAREL else 1
        assert int(r["programs"]) * stride == int(r["real"])
        assert (
            int(r["first"]) == int(r["real"])
            if r["first"]
            else float(r["wall_seconds"]) >= SECONDS - 0.00001
        )
        improvements = json.loads(r["improvements"])
        assert isclose(improvements[-1][1], float(r["best_return"]), abs_tol=1e-9)
        prefix_best = max(v for ex, v in improvements if ex <= 100)
        matched = saved[key].hexdigest() == r["prefix_sha256"] if key in saved else None
        checks.append(
            dict(
                task=key[0],
                method=key[1],
                seed=key[2],
                same_program_sequence=matched,
                same_best_return_by_100=isclose(
                    prefix_best, prior_best[key], abs_tol=1e-9
                ),
            )
        )
    return checks


def write(name, rows):
    with (OUTPUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def figure(groups):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 5.7), layout="constrained")
    counts = [int(r["real"]) for group in groups.values() for r in group]
    limits = (10 ** floor(log10(min(counts))), 10 ** ceil(log10(max(counts))))
    for ax, task, label in zip(axes.flat, [*BOARDS, *KAREL], LABELS, strict=True):
        methods = (
            ["linear_gp", "model_beam"]
            if task in BOARDS
            else PROTOCOL["karel"]["methods"]
        )
        for i, m in enumerate(methods):
            for r in groups[task, m]:
                seed = int(r["seed"])
                y = i + (seed / (len(groups[task, m]) - 1) - 0.5) * 0.45
                ax.plot(
                    int(r["real"]),
                    y,
                    marker="o" if r["first"] else ">",
                    markeredgecolor=COLORS[i],
                    markerfacecolor=COLORS[i] if r["first"] else "white",
                    markersize=5,
                    linestyle="none",
                )
        ax.axvline(100, color="#a1a1a1", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xlim(*limits)
        ax.set(
            yticks=range(len(methods)),
            yticklabels=[NAMES[m] for m in methods] if ax in axes[:, 0] else [],
        )
        ax.set_ylim(len(methods) - 0.55, -0.45)
        ax.set_title(label, fontsize=12)
        ax.grid(axis="x", alpha=0.16)
    fig.supxlabel("Actual environment executions (log scale)")
    fig.suptitle(
        "Filled circle = first solution     ·     Open triangle = still unsolved at timeout",
        fontsize=12,
    )
    fig.savefig(OUTPUT / "first_solutions.pdf")
    fig.savefig(OUTPUT / "first_solutions.png", dpi=180)
    plt.close(fig)


def number_range(low, high):
    if low is None:
        return "—"
    return f"{low:,}" if low == high else f"{low:,}–{high:,}"


def report(rows, summary, checks):
    lines = [
        "# How many actual executions to the first solution?",
        "",
        "Each method started from scratch on the same tasks and optimizer seeds as the 100-execution pilot. "
        "This time the limit was ten seconds per seed, with no limit on actual executions. "
        "The last column shows how many executions unfinished runs completed. The eventual first solution for each such run lies beyond its recorded count, if it occurs.",
        "",
        "| Task | Method | Solved | Median executions, all seeds solved | First solution range | Executions completed in timed-out runs |",
        "|---|---|---:|---:|---:|---:|",
    ]
    display = dict(zip([*BOARDS, *KAREL], LABELS, strict=True))
    for r in summary:
        middle = r["median_first_all_solved"]
        middle_text = f"{middle:,g}" if middle is not None else "—"
        first_range = number_range(r["first_min"], r["first_max"])
        timeout_range = number_range(r["timeout_min"], r["timeout_max"])
        lines.append(
            f"| {display[r['task']]} | {NAMES[r['method']]} | {r['solved']}/{r['seeds']} | "
            f"{middle_text} | {first_range} | {timeout_range} |"
        )
    total = sum(int(r["real"]) for r in rows)
    prefix_count = sum(c["same_program_sequence"] is not None for c in checks)
    timeouts = [float(r["wall_seconds"]) for r in rows if not r["first"]]
    timing = (
        (
            f"Actual wall times for unfinished runs were {min(timeouts):.3f}–{max(timeouts):.3f} seconds, "
            "including any candidate already admitted when time expired. "
        )
        if timeouts
        else ""
    )
    lines.extend(
        [
            "",
            "An actual execution means running one complete program on one start. Testing a Karel candidate costs four executions. "
            "The median is the midpoint of the two middle counts when there are ten seeds. Each seed remains in its group.",
            "",
            f"These {len(rows)} fresh searches consumed **{total:,} actual executions**, including initialization, training and repeated candidates. "
            f"{timing}"
            f"The program sequence through 100 executions or first success matched in {sum(c['same_program_sequence'] is True for c in checks)}/{prefix_count} runs with historical program records. "
            f"Best return through that point matched in {sum(c['same_best_return_by_100'] for c in checks)}/{len(checks)} runs.",
            "",
            "![Executions preceding success or timeout, with one point per seed](first_solutions.png)",
            "",
            "[Protocol and exact commands](protocol.md) · [Vector figure](first_solutions.pdf) · [Summary CSV](summary.csv) · [Success by execution budget](success_by_budget.csv) · [Prefix checks](prefix_checks.csv)",
            "",
            "[Sokoban seeds](sokoban.csv) · [Stair-climbing seeds](StairClimberSparse.csv) · [Maze seeds](MazeSparse.csv) · [Top-off seeds](TopOff.csv)",
        ]
    )
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n")


def main():
    rows = [r for g in ("sokoban", *KAREL) for r in read(OUTPUT / (g + ".csv"))]
    keys = {(r["task"], r["method"], int(r["seed"])) for r in rows}
    expected = set(
        product(BOARDS, ["linear_gp", "model_beam"], PROTOCOL["sokoban"]["seeds"])
    )
    expected.update(
        product(KAREL, PROTOCOL["karel"]["methods"], PROTOCOL["karel"]["seeds"])
    )
    assert len(rows) == len(expected) and expected == keys
    checks = prefix_audit(rows)
    write("prefix_checks.csv", checks)
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"], r["method"]].append(r)
    summary, thresholds = [], []
    for (task, m), rs in groups.items():
        successes = [int(r["first"]) for r in rs if r["first"]]
        unfinished = [int(r["real"]) for r in rs if not r["first"]]
        for budget in (100, 250, 500, 1000, 2000, 5000, 10000):
            solved = sum(n <= budget for n in successes)
            unknown = sum(n < budget for n in unfinished)
            thresholds.append(
                dict(
                    task=task,
                    method=m,
                    executions=budget,
                    seeds=len(rs),
                    known_solved=solved,
                    known_unsolved=len(rs) - solved - unknown,
                    unknown_after_timeout=unknown,
                )
            )
        summary.append(
            dict(
                task=task,
                method=m,
                seeds=len(rs),
                solved=len(successes),
                first_min=min(successes, default=None),
                first_max=max(successes, default=None),
                median_first_all_solved=median(successes)
                if len(successes) == len(rs)
                else None,
                timed_out=len(unfinished),
                timeout_min=min(unfinished, default=None),
                timeout_max=max(unfinished, default=None),
                actual_executions=sum(int(r["real"]) for r in rs),
                median_wall_seconds=median(float(r["wall_seconds"]) for r in rs),
            )
        )
    write("summary.csv", summary)
    write("success_by_budget.csv", thresholds)
    figure(groups)
    report(rows, summary, checks)
    print(
        "search executions", sum(int(r["real"]) for r in rows), "in", len(rows), "runs"
    )
    print(
        "mismatched program prefixes",
        sum(c["same_program_sequence"] is False for c in checks),
        "mismatched returns",
        sum(not c["same_best_return_by_100"] for c in checks),
    )


if __name__ == "__main__":
    main()
