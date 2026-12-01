"""Plot the fixed-total deeper-reward spacing comparison."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .reward_sparsity_study import MODES
from .search import STUDY_METHODS


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"random": "Uniform random", "hill": "Hill climbing",
          "reinforce": "Terminal REINFORCE", "hill_sideways": "Sideways hill",
          "cem": "Categorical CEM", "behavior_random": "Behavior random",
          "hill_trace_cache": "Trace-cache hill"}
MODE_LABELS = {"none": "None*", "late": "Near goal", "periodic": "Every ~3 hosts",
               "dense": "Every host"}
MODE_COLORS = {"none": "#6b7280", "late": "#d97706", "periodic": "#2563eb", "dense": "#059669"}


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def plot_summary(output):
    rows = read_csv(output / "summary.csv")
    hosts = sorted({int(row["hosts"]) for row in rows})
    fig, axes = plt.subplots(len(hosts), 2, figsize=(13, 9), constrained_layout=True)
    for row_index, n in enumerate(hosts):
        for col, field in enumerate(("fraction", "median_best_depth")):
            ax = axes[row_index, col]
            data = np.full((len(STUDY_METHODS), len(MODES)), np.nan)
            counts = np.zeros_like(data)
            for row in rows:
                if int(row["hosts"]) != n:
                    continue
                i, j = STUDY_METHODS.index(row["method"]), MODES.index(row["reward_mode"])
                data[i, j] = (float(row["fraction"]) if field == "fraction"
                              else float(row["median_best_depth"]) / (n - 1))
                counts[i, j] = int(row["solved"])
            image = ax.imshow(data, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
            ax.set_xticks(range(len(MODES)), [MODE_LABELS[m] for m in MODES], rotation=15, ha="right")
            ax.set_yticks(range(len(STUDY_METHODS)), [LABELS[m] for m in STUDY_METHODS])
            ax.set_title(f"{n} hosts · {'solutions' if col == 0 else 'median depth reached'}", fontsize=12)
            for i in range(len(STUDY_METHODS)):
                for j in range(len(MODES)):
                    value = data[i, j]
                    label = f"{int(counts[i,j])}/5" if col == 0 else f"{value:.0%}"
                    ax.text(j, i, label, ha="center", va="center", fontsize=9,
                            color="white" if value > .55 else "#142a3b")
            fig.colorbar(image, ax=ax, shrink=.78, label="Fraction")
    fig.suptitle("Deeper reward placement under a three-second search cap", fontsize=15)
    fig.savefig(output / "reward_sparsity_summary.png", dpi=170)
    plt.close(fig)


def plot_paths(output, hosts=12, seed=0):
    settings = json.loads((output / "settings.json").read_text())
    baseline = Path(settings["baseline_sparse_results"])
    fig, axes = plt.subplots(len(STUDY_METHODS), 1, figsize=(10, 14), sharex=True,
                             constrained_layout=True)
    for i, method in enumerate(STUDY_METHODS):
        ax = axes[i]
        for mode in MODES:
            path = ((baseline / "events" / f"h{hosts}_s{seed}_{method}.csv") if mode == "none"
                    else (output / "events" / f"{mode}_h{hosts}_s{seed}_{method}.csv"))
            if not path.exists():
                continue
            events = read_csv(path)
            times = [float(event["seconds"]) for event in events]
            depths = [float(event["best_furthest_host"]) / (hosts - 1) for event in events]
            if times:
                ax.step([0] + times + [3], [0] + depths + [depths[-1]], where="post",
                        label=MODE_LABELS[mode], color=MODE_COLORS[mode], lw=1.6)
            first = next((event for event in events if event["success"] == "True"), None)
            if first:
                ax.scatter([float(first["seconds"])], [1], marker="*", s=70,
                           color=MODE_COLORS[mode], edgecolor="white", linewidth=.5, zorder=5)
        ax.set_ylabel(LABELS[method], fontsize=10)
        ax.set_ylim(-.03, 1.06)
        ax.set_xlim(0, 3)
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower right", ncol=4, fontsize=9)
    axes[-1].set_xlabel("Wall time (seconds)")
    fig.suptitle(f"Best chain depth over time · {hosts} hosts, seed {seed}", fontsize=15)
    fig.savefig(output / "reward_sparsity_paths.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/ctf_reward_sparsity")
    parser.add_argument("--hosts-for-paths", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    plot_summary(args.output)
    plot_paths(args.output, args.hosts_for_paths, args.seed)


if __name__ == "__main__":
    main()
