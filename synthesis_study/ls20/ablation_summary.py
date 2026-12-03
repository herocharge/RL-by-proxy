"""Audit the paired LS20 searches, generator probes and held-out dynamics predictions."""

import argparse
import gzip
import json
import random
from itertools import islice
from pathlib import Path
from statistics import mean, median

from ..report import wilson
from ..upstream import release
from .ablation import CAP, DEST, VARIANTS
from .environment import make_dsl
from .exploration import METHODS as ORIGINAL_METHODS, WARMUP, choose
from .exploration_model import Ensemble, imagine
from .exploration_summary import prediction_check
from .generator_probe import CHECKPOINT, PROBES
from .scale import DEST as ORIGINAL
from .study import DEST as FIRST_BASELINES, METHODS as BASELINES
from .trace_diagnosis import write_csv


def read(path):
    with gzip.open(path, "rt") as file:
        yield from map(json.loads, file)


def audit_search(root, method, seed):
    stem = root / "runs" / f"{method}_{seed}"
    row = json.loads(stem.with_suffix(".json").read_text())
    assert (row.get("variant", row["method"]), row["seed"], row["cap"]) == (
        method,
        seed,
        CAP,
    )
    old_prefix = []
    if method in BASELINES:
        old_prefix = list(
            read(FIRST_BASELINES / "runs" / stem.with_suffix(".jsonl.gz").name)
        )
        assert len(old_prefix) == CHECKPOINT
    settings = row.get("settings", {})
    siblings = settings.get("completions", 2)
    pool = settings.get("families", 8) * siblings
    paths = max(1, settings.get("member_rollouts", 0))
    warmup = []
    if settings and siblings == 2 and pool == 16:
        warmup = list(
            islice(
                read(ORIGINAL / "runs" / f"learned_disagreement_{seed}.jsonl.gz"),
                WARMUP,
            )
        )
    tie_rng = random.Random(seed + 101)
    actions = imagined = steps = 0
    solved = []
    for i, event in enumerate(read(stem.with_suffix(".jsonl.gz")), 1):
        assert event["execution"] == i
        assert event["success"] == any(
            reward == 1 for _, _, _, reward, _ in event["trace"]
        )
        if i <= len(old_prefix):
            assert event == old_prefix[i - 1], (method, seed, i)
        if i <= len(warmup):
            assert all(
                event[k] == warmup[i - 1][k] for k in ("program", "success", "trace")
            )
        actions += len(event["trace"])
        if event["success"]:
            solved.append(i)
        if "imagined_scores" in event:
            scores = event["imagined_scores"]
            lengths = event["imagined_lengths"]
            assert len(scores) == len(lengths) == pool
            criterion = (
                lengths if row["method"] in ("length", "learned_length") else scores
            )
            if i <= WARMUP or row["method"] == "random":
                criterion = [0.0] * pool
            assert event["choice"] == choose(criterion, tie_rng, siblings)
            imagined += paths * pool
            steps += round(sum(lengths) * paths)
    assert i == row["executions"] == (row["first"] or CAP)
    assert solved == ([i] if row["first"] else [])
    assert actions == row["actions"]
    if method not in BASELINES:
        assert (imagined, steps) == (row["imagined"], row["imagined_steps"])
    return dict(
        method=method,
        seed=seed,
        first=row["first"],
        executions=i,
        success=bool(solved),
        actions=actions,
        seconds=row["seconds"],
        imagined=row["imagined"],
        imagined_steps=row.get("imagined_steps"),
        updates=row["updates"],
        contexts_at_stop=row.get("context_entries"),
        generator_parameters=row.get("generator_parameters"),
        archive_prefix_checked=len(old_prefix),
    )


def verify_forecasts(dsl):
    # Replay the selected program in seed zero against the model as it was at selection.
    for method, (_, cfg) in VARIANTS.items():
        model = Ensemble(907, cfg.ensemble_size, cfg.history_length)
        rng = random.Random(34567)
        for event in read(DEST / "runs" / f"{method}_0.jsonl.gz"):
            chosen = event["choice"]
            members = [None]
            if cfg.member_rollouts:
                draws = [
                    rng.sample(range(cfg.ensemble_size), cfg.member_rollouts)
                    for _ in event["imagined_scores"]
                ]
                members = draws[chosen]
            if (
                event["execution"] <= WARMUP
                or event["execution"] % 101 == 0
                or event["success"]
            ):
                program = dsl.parse_str_to_node(event["program"])
                predicted = [imagine(program, model, 25, k) for k in members]
                for values, field in zip(
                    zip(*predicted), ("imagined_scores", "imagined_lengths")
                ):
                    assert abs(mean(values) - event[field][chosen]) < 1e-10
            model.learn(event["trace"])


def summarize_search():
    per_seed, curves = [], []
    sources = [
        (DEST / "baselines", BASELINES),
        (ORIGINAL, ORIGINAL_METHODS),
        (DEST, VARIANTS),
    ]
    for root, methods in sources:
        for method in methods:
            runs = [audit_search(root, method, seed) for seed in range(10)]
            per_seed.extend(runs)
            firsts = sorted(r["first"] for r in runs if r["first"])
            for budget in (100, 250, 500, 512, 1000, 1024, 1500, 2000, CAP):
                wins = sum(x <= budget for x in firsts)
                lo, hi = wilson(wins, len(runs))
                curves.append(
                    dict(
                        method=method,
                        budget=budget,
                        solved=wins,
                        seeds=len(runs),
                        wilson_low=lo,
                        wilson_high=hi,
                        mean_executions_through_budget=mean(
                            min(budget, r["executions"]) for r in runs
                        ),
                        first_to_solve_half=firsts[4] if wins >= 5 else None,
                    )
                )
    write_csv(DEST / "per_seed.csv", per_seed)
    write_csv(DEST / "comparison.csv", curves)
    paired = []
    outcomes = {(r["method"], r["seed"]): r for r in per_seed}
    reference = "learned_disagreement"
    contrasts = [
        (m, reference) for _, methods in sources for m in methods if m != reference
    ]
    contrasts.extend(
        [
            ("five_member_paths", "one_member_path"),
            ("four_completions", "four_same_cost"),
            ("learned_length", "length"),
            ("length_credit", "learned_length"),
        ]
    )
    for method, other in contrasts:
        pairs = [(outcomes[method, s], outcomes[other, s]) for s in range(10)]
        # Censoring after the last execution ranks behind any observed success.
        times = [(a["first"] or CAP + 1, b["first"] or CAP + 1) for a, b in pairs]
        paired.append(
            dict(
                method=method,
                compared_with=other,
                earlier=sum(a < b for a, b in times),
                later=sum(a > b for a, b in times),
                same_solved=sum(a == b <= CAP for a, b in times),
                both_unsolved=sum(a == b == CAP + 1 for a, b in times),
                mean_difference_in_capped_executions=mean(
                    a["executions"] - b["executions"] for a, b in pairs
                ),
            )
        )
    write_csv(DEST / "paired.csv", paired)
    plot_search(per_seed)


def plot_search(rows):
    import matplotlib.pyplot as plt

    panels = [
        (
            "What does training the generator add?",
            [
                ("random", "Random selection"),
                ("length", "Frozen, rank by length"),
                ("frozen_disagreement", "Frozen, rank by disagreement"),
                ("shuffled_credit", "Trained, shuffled credit"),
                ("learned_length", "Train and rank by length"),
                ("length_credit", "Train on length, rank by disagreement"),
                ("learned_disagreement", "Train and rank by disagreement"),
            ],
        ),
        (
            "What changes with capacity or more imagined trajectories?",
            [
                ("learned_disagreement", "Original learned generator"),
                ("history4", "Remember four previous steps"),
                ("ensemble10", "Use ten predictors"),
                ("hidden64", "Double generator width"),
                ("four_completions", "8 partial programs × 4 completions"),
                ("four_same_cost", "4 partial programs × 4 completions"),
                ("one_member_path", "1 model trajectory per candidate"),
                ("five_member_paths", "5 model trajectories per candidate"),
            ],
        ),
    ]
    fig, axes = plt.subplots(
        2, 1, figsize=(9.8, 7.8), gridspec_kw={"height_ratios": [7, 8]}
    )
    for ax, (title, methods) in zip(axes, panels):
        for y, (method, label) in enumerate(methods):
            group = [r for r in rows if r["method"] == method]
            wins = sorted(r["first"] for r in group if r["success"])
            color = "#1c5772" if method == "learned_disagreement" else "#377c6e"
            # Offset dots within a row so nearby first solutions remain visible.
            offsets = [((i % 3) - 1) * 0.135 for i in range(len(wins))]
            ax.scatter(wins, [y + d for d in offsets], color=color, s=31, zorder=3)
            ax.text(
                1.01,
                y,
                f"{len(wins)} / {len(group)}",
                transform=ax.get_yaxis_transform(),
                va="center",
                color=color,
            )
        ax.set_yticks(range(len(methods)), [label for _, label in methods])
        ax.set_ylim(len(methods) - 0.5, -0.5)
        ax.set_xticks([0, 512, 1024, 1536, 2048])
        ax.set_xlim(0, CAP)
        ax.grid(axis="x", alpha=0.23)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(title, loc="left", fontsize=12, pad=13, weight="bold")
    axes[-1].set_xlabel("Real executions until first successful program")
    fig.subplots_adjust(left=0.34, right=0.91, top=0.94, bottom=0.09, hspace=0.37)
    fig.savefig(DEST / "first_solutions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def summarize_probes(upstream):
    stats, accuracy = [], []
    with release(upstream):
        dsl = make_dsl()
        for seed in range(10):
            training = list(
                islice(
                    read(ORIGINAL / "runs" / f"learned_disagreement_{seed}.jsonl.gz"),
                    CHECKPOINT,
                )
            )
            assert len(training) == CHECKPOINT and not any(
                e["success"] for e in training
            )
            used = {e["program"] for e in training}
            probes = []
            for policy in ("frozen", "learned"):
                events = list(
                    read(DEST / "generator_probes" / f"{policy}_{seed}.jsonl.gz")
                )
                assert len(events) == PROBES
                lengths = [len(e["trace"]) for e in events]
                stats.append(
                    dict(
                        seed=seed,
                        generator=policy,
                        executions=len(events),
                        success=sum(e["success"] for e in events),
                        key=sum(e["key"] for e in events),
                        corridor=sum(e["corridor"] for e in events),
                        actions=sum(lengths),
                        median_actions=median(lengths),
                        zero_actions=sum(n == 0 for n in lengths),
                        at_least_15_actions=sum(n >= 15 for n in lengths),
                        contains_repeat=sum(" REPEAT " in e["program"] for e in events),
                        distinct_programs=len({e["program"] for e in events}),
                        distinct_action_sequences=len(
                            {tuple(t[1] for t in e["trace"]) for e in events}
                        ),
                    )
                )
                if policy == "frozen":
                    for e in events:
                        if e["trace"] and e["program"] not in used:
                            used.add(e["program"])
                            probes.append(
                                (dsl.parse_str_to_node(e["program"]), e["trace"])
                            )
            for name, members, history in [
                ("default", 5, 2),
                ("ensemble10", 10, 2),
                ("history4", 5, 4),
            ]:
                row = prediction_check(training, probes, seed, members, history)
                accuracy.append(dict(seed=seed, model=name, **row))
    write_csv(DEST / "generator_probe_summary.csv", stats)
    write_csv(DEST / "model_accuracy.csv", accuracy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--part", choices=("search", "probes", "both"), default="both")
    args = parser.parse_args()
    if args.part in ("search", "both"):
        summarize_search()
        with release(args.upstream):
            verify_forecasts(make_dsl())
    if args.part in ("probes", "both"):
        summarize_probes(args.upstream)


if __name__ == "__main__":
    main()
