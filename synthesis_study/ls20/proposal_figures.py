"""Summarize held-out prediction counts and plot paired LS20 search results."""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from .level_two_summary import read
from .proposal_ablation import DEST
from .trace_diagnosis import write_csv


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def retention(root):
    totals = defaultdict(Counter)
    for path in sorted((root / "retention").glob("seed_*.csv")):
        rows = load(path)
        final = max(int(r["checkpoint"]) for r in rows)
        for r in rows:
            stages = []
            if int(r["checkpoint"]) == 512:
                stages.append("512")
            if int(r["checkpoint"]) == 2048:
                stages.append("2048")
            if int(r["checkpoint"]) == final:
                stages.append("final")
            for at in stages:
                for level in ("all", r["level"]):
                    for familiar in ("all", r["familiar"]):
                        dest = totals[
                            r["seed"], r["probe"], at, r["model"], level, familiar
                        ]
                        dest.update(
                            {
                                key: int(r[key])
                                for key in (
                                    "actions",
                                    "observation_errors",
                                    "persistence_errors",
                                    "wrong_bits",
                                    "reward_positives",
                                    "predicted_positives",
                                    "true_positives",
                                    "terminal_errors",
                                    "true_terminals",
                                    "detected_terminals",
                                )
                            }
                        )
    keys = ("seed", "probe", "stage", "model", "level", "familiar")
    per = [dict(zip(keys, k), **c) for k, c in sorted(totals.items())]
    write_csv(root / "retention_per_seed.csv", per)
    pooled = defaultdict(Counter)
    for (seed, *key), c in totals.items():
        pooled[tuple(key)].update(c)
    output = [
        dict(zip(keys[1:], k), **c, error_rate=c["observation_errors"] / c["actions"])
        for k, c in sorted(pooled.items())
    ]
    write_csv(root / "retention_pooled.csv", output)
    return per, output


def unranked_probes(root):
    rows = []
    for path in sorted((root / "probes").glob("seed_*.csv")):
        for summary in load(path):
            name = f"{summary['method']}_{summary['seed']}.jsonl.gz"
            earlier_entries = set()
            earlier_paths = set()
            totals = Counter()

            def entry_and_path(event):
                trace = event["trace"]
                actions = bytes(int(step[1][-1]) for step in trace)
                jump = next((j for j, step in enumerate(trace, 1) if step[3]), 0)
                return actions[:jump], actions

            for event in islice(read(root / "runs" / name), int(summary["checkpoint"])):
                entry, actions = entry_and_path(event)
                if entry:
                    earlier_entries.add(entry)
                    earlier_paths.add(actions)
            for event in read(root / "probes" / name):
                entry, actions = entry_and_path(event)
                if entry:
                    totals["entries"] += 1
                    totals["unseen_entry_paths"] += entry not in earlier_entries
                    totals["unseen_full_paths"] += actions not in earlier_paths
            assert totals["entries"] == int(summary["entries"])
            rows.append(
                dict(
                    summary,
                    unseen_entry_paths=totals["unseen_entry_paths"],
                    unseen_full_paths=totals["unseen_full_paths"],
                )
            )
    if rows:
        write_csv(root / "unranked_probes.csv", rows)


LABELS = {
    "control": "Control · GRU 32",
    "gru64": "GRU 64",
    "gru128": "GRU 128",
    "trace_replay": "Replay old traces",
    "pool32": "32 candidates",
    "rewarded_programs": "Imitate rewarded programs",
    "neural_model": "Neural world model",
}


def figure(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load(root / "matched_per_seed.csv")
    budget = max(int(r["executions"]) for r in rows)
    names = list(dict.fromkeys(r["method"] for r in rows))
    seeds = sorted({int(r["seed"]) for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    for ax, key, title in zip(
        axes,
        ("entries", "distinct_first_8_level2_actions"),
        ("Programs reaching level 2", "Distinct opening eight moves on level 2"),
        strict=True,
    ):
        for j, seed in enumerate(seeds):
            values = [
                int(
                    next(
                        r[key]
                        for r in rows
                        if r["method"] == name and int(r["seed"]) == seed
                    )
                )
                for name in names
            ]
            ax.scatter(
                values,
                [i + (j - (len(seeds) - 1) / 2) * 0.08 for i in range(len(names))],
                label=f"Seed {seed}",
                s=38,
                marker=("o", "^", "s", "D", "X")[j % 5],
            )
        ax.set(title=title, xlabel=f"Per seed through {budget:,} executions")
        ax.set_xscale("symlog", linthresh=5)
        xmax = max(int(r[key]) for r in rows)
        ticks = [
            n
            for n in (0, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 4000)
            if n <= xmax
        ]
        ax.set_xticks(ticks, labels=[str(t) for t in ticks])
        ax.grid(axis="x", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(names)), [LABELS[n] for n in names])
    axes[0].invert_yaxis()
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=len(seeds),
        frameon=False,
    )
    fig.savefig(root / "paired_search.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEST)
    args = p.parse_args()
    retention(args.root)
    unranked_probes(args.root)
    figure(args.root)
