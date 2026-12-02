"""Audit recorded executions and regenerate the tables and figure without running search."""

import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .common import OUT, PROTOCOL

ROOT = OUT.parents[1]
OLD = ROOT / "results/sokoban_proxy"
TASKS = ("StairClimberSparse", "MazeSparse", "TopOff")
PHASES = ("sokoban_lgp", "karel_baseline", "karel_models")
HISTORICAL = ("baselines", "models", "controls")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(phase):
    sokoban = phase == "sokoban_lgp"
    cfg = PROTOCOL["sokoban" if sokoban else "karel"]
    tasks = cfg["boards"] if sokoban else TASKS
    methods = (
        ["linear_gp"]
        if sokoban
        else (cfg["methods"][:1] if phase == "karel_baseline" else cfg["methods"][1:])
    )
    key = "board" if sokoban else "task"
    rows = read(OUT / (phase + ".csv"))
    expected = set(product(tasks, methods, cfg["seeds"]))
    events = defaultdict(list)
    with gzip.open(OUT / (phase + ".jsonl.gz"), "rt") as f:
        for line in f:
            e = json.loads(line)
            events[e[key], e.get("method", "linear_gp"), e["seed"]].append(e)
    assert set(events) == expected and len(rows) == len(expected)
    for row in rows:
        group = events.pop((row[key], row["method"], int(row["seed"])))
        steps = 0
        first = None
        rewards = []
        stride = 1 if sokoban else len(cfg["starts"])
        for i, e in enumerate(group, 1):
            assert e["execution"] == i * stride
            if sokoban:
                solved = e["success"]
                reward = e["reward"]
                steps += e["steps"]
            else:
                episodes = e["episodes"]
                assert [ep["start"] for ep in episodes] == cfg["starts"]
                for ep in episodes:
                    obs = ep["initial"]
                    assert isinstance(obs, int) and 0 <= obs < 32
                    for before, action, after, _, _ in ep["trace"]:
                        assert obs == before and 0 <= after < 32
                        obs = after
                    assert math.isclose(
                        sum(step[3] for step in ep["trace"]), ep["reward"], abs_tol=1e-9
                    )
                    steps += len(ep["trace"])
                reward = mean(ep["reward"] for ep in episodes)
                assert math.isclose(reward, e["mean_return"], abs_tol=1e-9)
                solved = all(ep["reward"] >= 1 - 1e-9 for ep in episodes)
            rewards.append(reward)
            if solved:
                assert first is None
                first = e["execution"]
        assert first == (int(row["first"]) if row["first"] else None)
        assert len(group) * stride == int(row["real"]) == (first or PROTOCOL["cap"])
        assert steps == int(row["primitive_steps" if sokoban else "steps"])
        assert math.isclose(max(rewards), float(row["best_return"]), abs_tol=1e-5)
    assert not events
    return rows


def wilson(wins, n):
    z = 1.959963984540054
    p = wins / n
    center = p + z * z / (2 * n)
    error = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    denom = 1 + z * z / n
    return max(0, (center - error) / denom), min(1, (center + error) / denom)


def figure(groups):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.2, 4.1), width_ratios=(1, 1.12), layout="constrained"
    )
    selections = [
        ("hill", "Hill climbing", "#66747a"),
        ("linear_gp", "Linear GP", "#bb5713"),
        ("model_beam", "Learned model + beam", "#126a71"),
    ]
    for method, label, color in selections:
        rows = groups["Sokoban", "simple", method]
        y = [
            sum(bool(r["first"]) and int(r["first"]) <= x for r in rows) / len(rows)
            for x in range(101)
        ]
        left.step(range(101), y, where="post", color=color, lw=2.5, label=label)
    left.set(
        xlim=(0, 100),
        ylim=(-0.04, 1.04),
        xlabel="Actual program executions",
        ylabel="Seeds with a solution",
        title="Sokoban calibration board · 5 seeds",
    )
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    left.grid(axis="y", alpha=0.18)
    left.legend(loc="center right", frameon=False)
    matrix = []
    for task in TASKS:
        reference = sorted(
            groups["Karel", task, "published_hc"], key=lambda r: int(r["seed"])
        )
        matrix.append([float(r["best_return"]) for r in reference])
    right.imshow(matrix, aspect="auto", vmin=0, vmax=1, cmap="GnBu")
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            right.text(
                j,
                i,
                f"{v:g}",
                ha="center",
                va="center",
                color="white" if v >= 0.7 else "#142b38",
                fontsize=8,
            )
    right.set(
        xticks=range(10),
        yticks=range(3),
        yticklabels=["Stairs", "Maze", "Top off"],
        xlabel="Optimizer seed",
        title="Karel · best mean return over four starts",
    )
    right.tick_params(length=0)
    fig.savefig(OUT / "comparison.png", dpi=210)
    fig.savefig(OUT / "comparison.pdf")
    plt.close(fig)


def main():
    fresh = {phase: audit(phase) for phase in PHASES}
    groups = defaultdict(list)
    historical = [r for phase in HISTORICAL for r in read(OLD / (phase + ".csv"))]
    hashes = {r["board"]: r["board_hash"] for r in fresh["sokoban_lgp"]}
    for row in historical:
        assert row["board_hash"] == hashes[row["board"]]
    for row in historical + fresh["sokoban_lgp"]:
        groups["Sokoban", row["board"], row["method"]].append(row)
    for row in fresh["karel_baseline"] + fresh["karel_models"]:
        groups["Karel", row["task"], row["method"]].append(row)
    summaries, curves, paired = [], [], []
    for (domain, task, method), rows in groups.items():
        by_seed = sorted(rows, key=lambda r: int(r["seed"]))
        assert [int(r["seed"]) for r in by_seed] == PROTOCOL[domain.lower()]["seeds"]
        info = dict(domain=domain, task=task, method=method, seeds=len(rows))
        first = [int(r["first"]) for r in rows if r["first"]]
        for cutoff in (10, 25, 50, 75, 100):
            wins = sum(f <= cutoff for f in first)
            low, high = wilson(wins, len(rows))
            curves.append(
                dict(
                    **info,
                    executions=cutoff,
                    solved=wins,
                    fraction=wins / len(rows),
                    wilson_low=low,
                    wilson_high=high,
                )
            )
        summaries.append(
            dict(
                **info,
                solved=len(first),
                mean_executions=mean(int(r["real"]) for r in rows),
                mean_best_return=mean(float(r["best_return"]) for r in rows),
                median_best_return=median(float(r["best_return"]) for r in rows),
                median_wall_seconds=median(float(r["wall_seconds"]) for r in rows),
                total_imagined=sum(int(r.get("imagined", 0)) for r in rows),
            )
        )
        if domain == "Karel" and method != "published_hc":
            reference = sorted(
                groups[domain, task, "published_hc"], key=lambda r: int(r["seed"])
            )
            for ref, row in zip(reference, by_seed, strict=True):
                paired.append(
                    dict(
                        task=task,
                        method=method,
                        seed=row["seed"],
                        baseline_first=ref["first"],
                        model_first=row["first"],
                        baseline_best=ref["best_return"],
                        model_best=row["best_return"],
                        delta_best=float(row["best_return"])
                        - float(ref["best_return"]),
                        ranked_batches=row["ranked_batches"],
                        reordered_batches=row["reordered_batches"],
                    )
                )
    write("summary.csv", summaries)
    write("success_curve.csv", curves)
    write("paired_karel.csv", paired)
    figure(groups)
    validation = json.loads((OUT / "validation.json").read_text())
    assert len(validation) == len(TASKS) * len(PROTOCOL["karel"]["starts"])
    assert all(
        math.isclose(r["expected"], r["replay"], abs_tol=1e-9) for r in validation
    )
    inputs = [
        p
        for phase in PHASES
        for p in [OUT / (phase + ".csv"), OUT / (phase + ".jsonl.gz")]
    ]
    inputs += sorted((ROOT / "synthesis_study").glob("*.py"))
    inputs += [OLD / (phase + ".csv") for phase in HISTORICAL] + [
        OUT / "validation.json",
        ROOT / "synthesis_study/protocol.json",
    ]
    manifest = dict(
        sokoban_source_commit="3e40023d022b34aa773912b61510824b63dd6c7f",
        karel_source_commit=PROTOCOL["karel"]["revision"],
        search_executions={
            p: sum(int(r["real"]) for r in rows) for p, rows in fresh.items()
        },
        verification_executions=len(validation),
        board_hashes=hashes,
        sha256={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in inputs
        },
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        manifest["search_executions"],
        "additional verification executions",
        len(validation),
    )


if __name__ == "__main__":
    main()
