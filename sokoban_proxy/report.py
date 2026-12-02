"""Summarize every seed, retaining failures at every checkpoint."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from ctf.metrics import wilson


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("results/sokoban_proxy"))
    args = p.parse_args()
    folder = args.output
    settings = json.loads((folder / "settings.json").read_text())
    cap = settings["calls"]
    rows = []
    groups = defaultdict(list)
    for phase in ("baselines", "models", "controls"):
        with (folder / (phase + ".csv")).open() as f:
            for r in csv.DictReader(f):
                rows.append(r)
                groups[r["board"], r["method"]].append(r)
    curve = []
    summary = []

    def metric(rs, k):
        return [float(r[k]) for r in rs]

    for (board, method), rs in groups.items():
        calls = metric(rs, "real")
        first = [int(r["first"]) for r in rs if r["first"]]
        assert sorted(int(r["seed"]) for r in rs) == sorted(settings["seeds"])
        assert all(
            (r["first"] and int(r["first"]) == int(r["real"]))
            or (not r["first"] and int(r["real"]) == cap)
            for r in rs
        )
        for r in rs:
            assert int(r["steps"]) <= 120 * int(r["real"])
            assert int(r["proposals"]) == int(r["real"]) + int(r["cache_hits"])
        checkpoints = sorted(
            {x for x in (1, 5, 10, 20, 25, 50, 75, 100, int(cap)) if x <= cap}
        )
        for cutoff in checkpoints:
            count = sum(k <= cutoff for k in first)
            lo, hi = wilson(count, len(rs))
            curve.append(
                dict(
                    board=board,
                    method=method,
                    executions=cutoff,
                    solved=count,
                    n=len(rs),
                    fraction=count / len(rs),
                    lo=lo,
                    hi=hi,
                )
            )
        summary.append(
            dict(
                board=board,
                method=method,
                n=len(rs),
                solved=len(first),
                median_first_among_solves=median(first) if first else "",
                mean_calls_consumed=sum(calls) / len(rs),
                median_peak=median(metric(rs, "peak_boxes")),
                median_final_best=median(metric(rs, "best_final_boxes")),
                median_best_return=median(metric(rs, "best_return")),
                median_wall_s=median(metric(rs, "wall_seconds")),
                real_total=int(sum(calls)),
                imagined_total=int(sum(metric(rs, "imagined"))),
            )
        )
    write(folder / "summary.csv", summary)
    write(folder / "success_curve.csv", curve)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {
        "random": "Uniform random",
        "cem": "Direct CEM",
        "memory_beam": "Exact memory + beam",
        "model_beam": "Learned model + beam",
        "model_cem": "Learned model + CEM",
        "prefix_actor": "Learned constructor",
        "gru_reinforce": "Return-only GRU",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    coincident = defaultdict(list)
    for m, label in names.items():
        fs = tuple(sorted(int(r["first"]) for r in groups["simple", m] if r["first"]))
        coincident[fs].append(label)
    for times, labels in coincident.items():
        fs = list(times)
        n = len(settings["seeds"])
        top = len(fs) / n
        axes[0].step(
            [0] + fs + [cap],
            [0] + [(i + 1) / n for i in range(len(fs))] + [top],
            where="post",
            label=" / ".join(labels),
            alpha=0.85,
        )
    axes[0].set(
        xlabel="Actual program executions",
        ylabel="Fraction of seeds solved",
        title="Calibration board",
        ylim=(-0.03, 1.05),
    )
    axes[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.17), frameon=False)
    import numpy as np

    x = np.arange(len(names))
    for j, board in enumerate(("boxoban0", "boxoban1")):
        means = [
            sum(metric(groups[board, m], "peak_boxes")) / len(groups[board, m])
            for m in names
        ]
        axes[1].bar(x + (0.34 * j - 0.17), means, width=0.34, label=f"Boxoban {j}")
    axes[1].set(
        xticks=x,
        xticklabels=list(names.values()),
        ylim=(0, 4.2),
        yticks=[0, 1, 2, 3, 4],
        title="Public boards",
        ylabel="Mean peak targets occupied (out of four)",
    )
    axes[1].tick_params(axis="x", labelrotation=45, labelsize=8)
    axes[1].legend()
    fig.savefig(folder / "comparison.png", dpi=150)
    print(
        "Search executions",
        sum(int(r["real"]) for r in rows),
        "across",
        len(rows),
        "runs",
    )


if __name__ == "__main__":
    main()
