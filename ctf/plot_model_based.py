"""Figures for the observable-trace world-model search study."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def select(rows, hosts, method=None, pool=None, mode="periodic"):
    return [row for row in rows if int(row["hosts"]) == hosts
            and row["reward_mode"] == mode
            and (method is None or row["method"] == method)
            and (pool is None or float(row["thinking_time_pool_seconds"]) == pool)]


def cumulative(first_calls, thresholds):
    return [sum(call <= threshold for call in first_calls) / 9 for threshold in thresholds]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT / "results/ctf_model_based")
    parser.add_argument("--baseline", type=Path, default=ROOT / "results/ctf_call_capped")
    args = parser.parse_args()
    main_rows = read_csv(args.root / "compare_5s/per_seed.csv")
    sweep_rows = read_csv(args.root / "cem_time_sweep/per_seed.csv")
    depth_rows = read_csv(args.root / "depth_cem_control/per_seed.csv")
    baseline = [row for row in read_csv(args.baseline / "per_seed.csv")
                if 1 <= int(row["seed"]) <= 9 and row["reward_mode"] == "periodic"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    ax = axes[0]
    thresholds = np.arange(0, 2001)
    series = [
        ("Model CEM · 5s", select(main_rows, 12, "model_cem", 5), "#0f766e"),
        ("Sideways hill", select(baseline, 12, "hill_sideways"), "#d97706"),
        ("REINFORCE", select(baseline, 12, "reinforce"), "#7c3aed"),
        ("Beam · 5s", select(main_rows, 12, "beam", 5), "#2563eb"),
        ("UCT · 5s", select(main_rows, 12, "uct", 5), "#dc2626"),
        ("Depth CEM", select(depth_rows, 12, "depth_cem"), "#64748b"),
    ]
    for label, rows, color in series:
        first = sorted(int(row["first_success_call"]) for row in rows if row["first_success_call"])
        values = np.searchsorted(first, thresholds, side="right") / len(rows)
        ax.step(thresholds, values, where="post", label=f"{label} ({len(first)}/9)",
                color=color, lw=2 if label.startswith("Model CEM") else 1.5)
    ax.set(xlim=(0, 2000), ylim=(0, 1.05), xlabel="Real evaluator calls",
           ylabel="Fraction with a verified solution",
           title="12 hosts · periodic deeper rewards")
    ax.grid(alpha=.2)
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[1]
    groups = [
        ("Model CEM\n1s", select(sweep_rows, 24, "model_cem", 1)),
        ("Model CEM\n5s", select(main_rows, 24, "model_cem", 5)),
        ("Model CEM\n20s", select(sweep_rows, 24, "model_cem", 20)),
        ("Beam\n5s", select(main_rows, 24, "beam", 5)),
        ("UCT\n5s", select(main_rows, 24, "uct", 5)),
        ("Depth\nCEM", select(depth_rows, 24, "depth_cem")),
        ("Sideways\nhill", select(baseline, 24, "hill_sideways")),
    ]
    values = [[int(row["best_furthest_host"]) for row in rows] for _, rows in groups]
    boxes = ax.boxplot(values, patch_artist=True, tick_labels=[label for label, _ in groups],
                       showfliers=False)
    for patch, color in zip(boxes["boxes"], ["#14b8a6", "#0f766e", "#115e59",
                                               "#60a5fa", "#f87171", "#94a3b8", "#fbbf24"]):
        patch.set(facecolor=color, alpha=.8)
    ax.axhline(23, color="#334155", ls="--", lw=1,
               label="Target host (root still required)")
    ax.set(ylabel="Deepest host reached", ylim=(-1, 24),
           title="24 hosts · depth within 2,000 calls")
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Learned observable-trace model with standard search planners", fontsize=14)
    fig.savefig(args.root / "sample_efficiency.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    pools = [1, 5, 20]
    all_cem = main_rows + sweep_rows
    for hosts, color in ((12, "#0f766e"), (24, "#c2410c")):
        counts = [sum(row["success"] == "True" for row in select(all_cem, hosts, "model_cem", pool))
                  for pool in pools]
        axes[0].plot(pools, counts, marker="o", color=color, lw=2, label=f"{hosts} hosts")
        for x, y in zip(pools, counts):
            axes[0].annotate(f"{y}/9", (x, y), xytext=(0, 7),
                             textcoords="offset points", ha="center", fontsize=9)
    axes[0].set(xscale="log", xticks=pools, xticklabels=[str(v) for v in pools],
                xlabel="Thinking-time pool per seed (seconds)", ylabel="Solved seeds",
                ylim=(-.5, 10), title="Verified solutions by thinking budget")
    axes[0].grid(alpha=.2)
    axes[0].legend()
    depth = [np.median([int(row["best_furthest_host"])
                        for row in select(all_cem, 24, "model_cem", pool)]) for pool in pools]
    axes[1].plot(pools, depth, marker="o", color="#115e59", lw=2)
    axes[1].set(xscale="log", xticks=pools, xticklabels=[str(v) for v in pools],
                xlabel="Thinking-time pool per seed (seconds)",
                ylabel="Median deepest host", ylim=(0, 24),
                title="24-host progress with model CEM")
    axes[1].axhline(23, color="#334155", ls="--", lw=1)
    axes[1].grid(alpha=.2)
    fig.savefig(args.root / "thinking_time.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, hosts in zip(axes, (12, 24)):
        paths = [
            ("Model CEM", args.root / "compare_5s/events" /
             f"h{hosts}_periodic_model_cem_t5_s1.csv", "#0f766e"),
            ("Beam", args.root / "compare_5s/events" /
             f"h{hosts}_periodic_beam_t5_s1.csv", "#2563eb"),
            ("UCT", args.root / "compare_5s/events" /
             f"h{hosts}_periodic_uct_t5_s1.csv", "#dc2626"),
            ("Sideways hill", args.baseline / "events" /
             f"periodic_h{hosts}_s1_hill_sideways.csv", "#d97706"),
        ]
        for label, path, color in paths:
            events = read_csv(path)
            calls = [0] + [int(row["evaluator_calls"]) for row in events]
            depths = [0] + [int(row["best_furthest_host"]) for row in events]
            ax.step(calls, depths, where="post", label=label, color=color, lw=1.7)
            first = next((row for row in events if row["success"] == "True"), None)
            if first is not None:
                ax.scatter([int(first["evaluator_calls"])],
                           [int(first["best_furthest_host"])], marker="*", s=90,
                           color=color, edgecolor="white", linewidth=.6, zorder=5)
        ax.set(xlim=(0, 2000), ylim=(-.5, hosts), xlabel="Real evaluator calls",
               ylabel="Best deepest host", title=f"{hosts} hosts · seed 1")
        ax.grid(alpha=.2)
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("How the searches progressed on one held-out seed", fontsize=14)
    fig.savefig(args.root / "search_paths.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
