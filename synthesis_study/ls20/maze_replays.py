"""Prepare selected real paths and their original imagined observations for replay."""

import argparse
import base64
import json
from pathlib import Path
import random

from ..upstream import release
from .environment import Episode, load_game, make_dsl
from .exploration import METHODS
from .exploration_model import Ensemble
from .exploration_summary import read_events
from .scale import DEST, EXIT
from .trace_diagnosis import imagined_trace, landmarks


def picks(events, seed):
    chosen = {}

    def add(i, label):
        chosen.setdefault(i, []).append(label)

    add(0, "First")
    rng = random.Random(1901 + seed)
    for lo, hi in ((0, 128), (128, 512), (512, 1024), (1024, 2048)):
        if lo < len(events):
            add(rng.randrange(lo, min(hi, len(events))), "Sample")
    best = 100
    for i, e in enumerate(events):
        distance = landmarks(e["locations"])["closest"]
        if distance is not None and distance < best:
            add(i, "First key match" if best == 100 else "Closer with key")
            best = distance
    add(len(events) - 1, "Solved" if events[-1]["success"] else "Budget reached")
    return chosen


def run_samples(dsl, method, seed):
    events = read_events(DEST, method, seed)
    indices = picks(events, seed)
    model = Ensemble(seed + 907)
    samples = []
    for idx, e in enumerate(events):
        if idx in indices:
            imagined, score = imagined_trace(dsl.parse_str_to_node(e["program"]), model)
            assert abs(score - e["imagined_scores"][e["choice"]]) < 1e-10
            locations = bytes(
                255 if p is None else p[1] * 11 + p[0] + 128 * p[2]
                for p in e["locations"]
            )
            samples.append(
                dict(
                    n=idx + 1,
                    label=" · ".join(indices[idx]),
                    win=e["success"],
                    path=base64.b64encode(locations).decode(),
                    actions="".join(str(t[1][-1]) for t in e["trace"]),
                    predicted="".join(a[-1] for a, _ in imagined),
                    matches="".join(
                        str(int(o == t[2])) for (_, o), t in zip(imagined, e["trace"])
                    ),
                )
            )
        model.learn(e["trace"])
    return dict(method=method, seed=seed, samples=samples)


def plot_example(cells, runs, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    run = next(
        r for r in runs if r["method"] == "learned_disagreement" and r["seed"] == 3
    )
    records = [s for s in run["samples"] if "key" in s["label"].lower()]
    fig, axes = plt.subplots(1, len(records), figsize=(10.3, 4.45), squeeze=False)
    blue, coral = "#326B91", "#BD4E29"
    for ax, record in zip(axes[0], records, strict=True):
        for x, y in cells:
            ax.add_patch(
                Rectangle(
                    (x - 0.5, y - 0.5),
                    1,
                    1,
                    facecolor="#EDF1F4",
                    edgecolor="white",
                    linewidth=0.8,
                )
            )
        path = base64.b64decode(record["path"])
        previous = None
        for value in path:
            if value == 255:
                previous = None
                continue
            pos = ((value % 128) % 11, (value % 128) // 11)
            if previous and abs(previous[0] - pos[0]) + abs(previous[1] - pos[1]) == 1:
                ax.plot(
                    [previous[0], pos[0]],
                    [previous[1], pos[1]],
                    color=coral if value >= 128 else blue,
                    ls="-" if value >= 128 else "--",
                    lw=2.5,
                )
            previous = pos
        for name, (x, y), marker in [
            ("Start", (7, 9), "o"),
            ("Switch", (4, 6), "D"),
            ("Exit", EXIT, "s"),
        ]:
            ax.scatter(
                x,
                y,
                marker=marker,
                facecolor="white",
                edgecolor="#243744",
                s=44,
                zorder=4,
            )
            ax.annotate(
                name,
                (x, y),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=8,
                color="#243744",
            )
        ax.set(xlim=(2, 11), ylim=(10, 1), aspect="equal")
        ax.axis("off")
        ax.set_title(f"Execution {record['n']}", fontsize=13, loc="left", pad=1)
        desc = (
            "Level completed"
            if record["win"]
            else "First matching key"
            if "First key" in record["label"]
            else "Closer with matching key"
        )
        ax.text(0.0, -0.045, desc, transform=ax.transAxes, fontsize=10)
    fig.suptitle(
        "How one search reached the exit",
        x=0.04,
        ha="left",
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.88,
        "Learned constructor · seed 3 · each program starts on the same square",
        fontsize=11,
    )
    fig.legend(
        [
            Line2D([], [], color=blue, ls="--", lw=2.5),
            Line2D([], [], color=coral, lw=2.5),
        ],
        ["Key differs from exit", "Key matches exit"],
        loc="lower left",
        bbox_to_anchor=(0.03, 0.015),
        frameon=False,
        ncol=2,
        fontsize=10,
    )
    fig.subplots_adjust(left=0.035, right=0.98, top=0.80, bottom=0.20, wspace=0.22)
    fig.savefig(output, dpi=185, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--out", default=DEST / "maze_samples.json", type=Path)
    a = p.parse_args()
    frame = Episode(load_game(a.source)).frame
    cells = [
        [x, y]
        for y, row in enumerate(frame[2:50:5, 1:56:5])
        for x, c in enumerate(row)
        if c in (0, 3, 9) or (x, y) == EXIT
    ]
    with release(a.upstream):
        dsl = make_dsl()
        runs = [run_samples(dsl, m, s) for m in METHODS for s in range(10)]
    for run in runs:
        for sample in run["samples"]:
            for location in base64.b64decode(sample["path"]):
                y, x = divmod(location % 128, 11)
                assert location == 255 or [x, y] in cells
    a.out.write_text(
        json.dumps(dict(cells=cells, runs=runs), separators=(",", ":")) + "\n"
    )
    plot_example(cells, runs, a.out.with_name("maze_progress.png"))


if __name__ == "__main__":
    main()
