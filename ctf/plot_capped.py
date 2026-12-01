"""Summarize the evaluator-call-capped CTF study."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"random": "Uniform random", "hill": "Original hill",
          "reinforce": "Terminal REINFORCE", "hill_sideways": "Sideways hill",
          "cem": "Categorical CEM", "behavior_random": "Behavior random",
          "hill_trace_cache": "Trace-cache hill"}
MODE_LABELS = {"late": "Near goal", "periodic": "Every ~3 hosts", "dense": "Every host"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results/ctf_call_capped")
    args = parser.parse_args()
    with (args.output / "summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    settings = json.loads((args.output / "settings.json").read_text())
    call_cap = settings["evaluator_call_cap"]
    seed_count = len(settings["seeds"])
    methods = settings["methods"]
    modes = settings["reward_modes"]
    hosts = sorted({int(row["hosts"]) for row in rows})
    fig, axes = plt.subplots(len(hosts), 3, figsize=(16, 9), constrained_layout=True)
    fields = (("fraction", "Solutions", "YlGnBu", 1),
              ("median_best_depth", "Median deepest host", "viridis", None),
              ("median_elapsed_seconds", "Median wall time (s)", "magma", None))
    for i, host_count in enumerate(hosts):
        for j, (field, title, cmap, maximum) in enumerate(fields):
            ax = axes[i, j]
            matrix = np.full((len(methods), len(modes)), np.nan)
            solved = np.zeros_like(matrix)
            for row in rows:
                if int(row["hosts"]) == host_count:
                    x = methods.index(row["method"])
                    y = modes.index(row["reward_mode"])
                    matrix[x, y] = float(row[field])
                    solved[x, y] = int(row["solved"])
            if maximum is None:
                maximum = host_count - 1 if field == "median_best_depth" else max(1, np.nanmax(matrix))
            image = ax.imshow(matrix, vmin=0, vmax=maximum, cmap=cmap, aspect="auto")
            ax.set_xticks(range(len(modes)), [MODE_LABELS[mode] for mode in modes],
                          rotation=20, ha="right")
            ax.set_yticks(range(len(methods)),
                          [LABELS[method] for method in methods])
            ax.set_title(f"{host_count} hosts · {title}")
            for x in range(len(methods)):
                for y in range(len(modes)):
                    value = matrix[x, y]
                    label = (f"{int(solved[x,y])}/{seed_count}" if field == "fraction"
                             else f"{value:.1f}" if field == "median_elapsed_seconds"
                             else f"{value:.0f}")
                    relative = value / maximum
                    dark_background = (relative > .55 if field == "fraction"
                                       else relative < .62 if field == "median_best_depth"
                                       else relative < .70)
                    ax.text(y, x, label, ha="center", va="center", fontsize=8.5,
                            color="white" if dark_background else "#152632")
            fig.colorbar(image, ax=ax, shrink=.75)
    fig.suptitle(f"CTF search with {call_cap:,} evaluator calls per run", fontsize=16)
    fig.savefig(args.output / "capped_summary.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
