"""Render scaling outcomes and sampled search paths as standalone PNG figures."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .search import STUDY_METHODS


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"random": "Uniform random", "hill": "Hill climbing",
          "reinforce": "Terminal REINFORCE", "hill_sideways": "Sideways hill",
          "cem": "Categorical CEM", "behavior_random": "Behavior random",
          "hill_trace_cache": "Trace-cache hill"}
COLORS = dict(zip(STUDY_METHODS, plt.get_cmap("tab10").colors[:len(STUDY_METHODS)]))


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def plot_summary(output):
    rows = read_csv(output / "summary.csv")
    hosts = sorted({int(row["hosts"]) for row in rows})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    solved = np.full((len(STUDY_METHODS), len(hosts)), np.nan)
    reached = np.full_like(solved, np.nan)
    counts = np.zeros_like(solved)
    seed_counts = np.zeros_like(solved)
    for row in rows:
        i, j = STUDY_METHODS.index(row["method"]), hosts.index(int(row["hosts"]))
        solved[i, j] = float(row["fraction"])
        reached[i, j] = float(row["median_best_depth"]) / max(1, hosts[j] - 1)
        counts[i, j] = int(row["solved"])
        seed_counts[i, j] = int(row["seeds"])
    for ax, data, title in ((axes[0], solved, "Found a solution"),
                            (axes[1], reached, "Deepest host reached")):
        image = ax.imshow(data, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        ax.set_title(title, fontsize=13)
        ax.set_xticks(range(len(hosts)), hosts)
        ax.set_xlabel("Hosts in chain")
        ax.set_yticks(range(len(STUDY_METHODS)), [LABELS[m] for m in STUDY_METHODS])
        for i in range(len(STUDY_METHODS)):
            for j in range(len(hosts)):
                value = data[i, j]
                label = f"{int(counts[i,j])}/{int(seed_counts[i,j])}" if ax is axes[0] else f"{value:.0%}"
                ax.text(j, i, label, ha="center", va="center", fontsize=10,
                        color="white" if value > .55 else "#142a3b")
        fig.colorbar(image, ax=ax, shrink=.78, label="Fraction")
    fig.suptitle("Three-second search budget per method and seed", fontsize=15)
    fig.savefig(output / "scaling_summary.png", dpi=170)
    plt.close(fig)


def plot_paths(output, seed=0, selected_hosts=(6, 12), select_success=False):
    metrics = read_csv(output / "per_seed.csv")
    by_key = {(int(row["hosts"]), int(row["seed"]), row["method"]): row for row in metrics}
    fig, axes = plt.subplots(len(STUDY_METHODS), len(selected_hosts), figsize=(13, 15),
                             sharex=True, sharey=True, constrained_layout=True)
    for col, hosts in enumerate(selected_hosts):
        for row_index, method in enumerate(STUDY_METHODS):
            ax = axes[row_index, col]
            if select_success:
                candidates = [row for row in metrics if int(row["hosts"]) == hosts and row["method"] == method]
                solved = [row for row in candidates if row["success"] == "True"]
                row = (min(solved, key=lambda item: float(item["first_success_seconds"])) if solved
                       else max(candidates, key=lambda item: int(item["best_furthest_host"])))
            else:
                row = by_key[(hosts, seed, method)]
            chosen_seed = int(row["seed"])
            path = output / "events" / f"h{hosts}_s{chosen_seed}_{method}.csv"
            events = read_csv(path) if path.exists() else []
            times = [float(event["seconds"]) for event in events]
            depths = [float(event["furthest_host"]) / (hosts - 1) for event in events]
            bests = [float(event["best_furthest_host"]) / (hosts - 1) for event in events]
            color = COLORS[method]
            ax.scatter(times, depths, s=8, color=color, alpha=.22, linewidths=0)
            if times:
                ax.step([0] + times + [float(row["elapsed_seconds"])],
                        [0] + bests + [bests[-1]], where="post", color=color, lw=1.7)
            if row["first_success_seconds"]:
                ax.scatter([float(row["first_success_seconds"])], [1], marker="*", s=85,
                           color="#238b45", edgecolor="white", linewidth=.5, zorder=5)
            ax.text(.98, .06, f"seed {chosen_seed} · {int(row['evaluator_calls']):,} evals · {int(row['candidate_proposals']):,} proposals",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                    bbox=dict(facecolor="white", alpha=.85, edgecolor="none", pad=2))
            ax.set_ylim(-.03, 1.06)
            ax.set_xlim(0, float(row["time_cap_seconds"]))
            ax.grid(axis="y", alpha=.18)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(LABELS[method], fontsize=10)
            if row_index == 0:
                ax.set_title(f"{hosts} hosts", fontsize=12)
            if row_index == len(STUDY_METHODS) - 1:
                ax.set_xlabel("Wall time (seconds)")
    title = ("Illustrative discoveries and deepest near misses" if select_success
             else f"Search paths from the same seed ({seed})")
    fig.suptitle(title, fontsize=15)
    fig.savefig(output / ("search_discoveries.png" if select_success else "search_paths.png"), dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/ctf_scaling")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    plot_summary(args.output)
    plot_paths(args.output, args.seed)
    plot_paths(args.output, select_success=True)


if __name__ == "__main__":
    main()
