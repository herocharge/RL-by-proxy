"""Audit full-history LS20 searches and reconstruct forecasts with a common 100-action limit."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import islice
import json
from pathlib import Path
import random

from ..report import wilson
from ..upstream import release
from .environment import make_dsl
from .level_two_summary import read
from .neural_dynamics import NeuralEnsemble
from .neural_replay_traces import imagined_steps, one_thread
from .proposal_ablation import BASE, DEST as PROPOSAL
from .proposal_summary import inspect, verify_winners
from .trace_diagnosis import write_csv


ROOT = PROPOSAL.parent / "ls20_neural_horizons"
CONTROL = PROPOSAL.parent / "ls20_neural_replay"
HORIZONS = (25, 50, 100)
STEPS = (1, 5, 10, 25, 50, 75, 100)
METRICS = (
    "eligible",
    "forecast_available",
    "action_match",
    "observation_match",
    "point_match",
    "prefix_match",
    "one_step_observation_match",
)
ARM = "neural_full_replay"


def trajectory_counts(trace, imagined, model, counters):
    # Keep programs ending in imagination in the denominator whenever the real program continues.
    limit = len(trace)
    first_error = next(
        (
            i
            for i, (real, pred) in enumerate(zip(trace, imagined), 1)
            if (real[1], real[2], real[3]) != (pred[0], pred[1], pred[3])
        ),
        min(limit, len(imagined)) + 1,
    )
    for t in STEPS:
        if limit < t:
            break
        obs, action, after, reward, _ = trace[t - 1]
        hist = tuple((s[0], s[1]) for s in trace[max(0, t - 5) : t - 1])
        one_step, _ = model.predict(hist, obs, action)
        pred = imagined[t - 1] if len(imagined) >= t else None
        values = dict(
            eligible=1,
            forecast_available=int(pred is not None),
            action_match=int(pred is not None and pred[0] == action),
            observation_match=int(pred is not None and pred[1] == after),
            point_match=int(
                pred is not None
                and (pred[0], pred[1], pred[3]) == (action, after, reward)
            ),
            prefix_match=int(t < first_error),
            one_step_observation_match=int(one_step[0] == after),
        )
        counters["real_reached_step", t].update(values)
        if limit >= 100:
            counters["same_real_100", t].update(values)


def block_counts(trace, imagined, blocks):
    if len(trace) < 100:
        return
    for end in (25, 50, 75, 100):
        start = end - 25
        pairs = list(zip(trace[start:end], imagined[start:end]))
        blocks[end].update(
            dict(
                programs=1,
                real_steps=25,
                forecast_steps=len(pairs),
                action_matches=sum(real[1] == pred[0] for real, pred in pairs),
                observation_matches=sum(real[2] == pred[1] for real, pred in pairs),
                joint_matches=sum(
                    (real[1], real[2], real[3]) == (pred[0], pred[1], pred[3])
                    for real, pred in pairs
                ),
                wrong_bits_given_forecast=sum(
                    (real[2] ^ pred[1]).bit_count() for real, pred in pairs
                ),
            )
        )


def diagnose(job):
    root, control, grammar, horizon, seed = job
    directory = control if horizon == 25 else root / f"h{horizon}"
    meta_path = directory / "runs" / f"{ARM}_{seed}.json"
    meta = json.loads(meta_path.read_text())
    assert (
        meta["seed"],
        meta["variant"],
        meta["method"],
        meta["horizon"],
        meta["cap"],
    ) == (seed, ARM, "learned_disagreement", horizon, 4096)
    assert meta["settings"] == asdict(BASE) and BASE.hidden == 32
    assert meta["real_action_limit"] is None and meta.get("replay_window") is None
    assert meta["world_model_parameters"] == 38170 and not meta.get(
        "imitation_updates", 0
    )
    assert meta["first"] or meta["executions"] == 4096
    full, _, _, winner = inspect(meta, directory, 4096, 4096)
    archive = meta_path.with_suffix(".jsonl.gz")
    if horizon != 25:
        old = control / "runs" / archive.name
        for current, baseline in zip(
            islice(read(archive), 16), islice(read(old), 16), strict=True
        ):
            assert all(
                current[k] == baseline[k] for k in ("choice", "program", "trace")
            )
    counts = defaultdict(Counter)
    blocks = defaultdict(Counter)
    forecast_totals = Counter()
    history, entries = [], []
    model = NeuralEnsemble(seed + 907)
    replay_rng = random.Random(seed + 43711)
    with release(grammar):
        dsl = make_dsl()
        for e in read(archive):
            tr = e["trace"]
            # Score this program before learning from its outcomes, for the original and extended horizons.
            imagined = imagined_steps(dsl, model, e, horizon, extend_to=100)
            trajectory_counts(tr, imagined, model, counts)
            block_counts(tr, imagined, blocks)
            rewards = e["imagined_rewards"]
            length = e["imagined_lengths"][e["choice"]]
            forecast_totals["positive_candidates"] += sum(r > 0 for r in rewards)
            forecast_totals["candidates"] += len(rewards)
            jumps = [t for t, s in enumerate(tr, 1) if s[3]]
            if jumps:
                t = jumps[0]
                entries.append(
                    dict(
                        seed=seed,
                        horizon=horizon,
                        execution=e["execution"],
                        first_reward_action=t,
                        second_reward_action=jumps[1] if len(jumps) == 2 else None,
                        level2_actions=(jumps[1] if len(jumps) == 2 else len(tr)) - t,
                        imagined_length=length,
                        within_chosen_length=t <= length,
                        overlap_level2_actions=max(
                            0, min(length, jumps[1] if len(jumps) == 2 else len(tr)) - t
                        ),
                        predicted_at_first_reward=t <= length
                        and imagined[t - 1][3] > 0,
                        predicted_return=rewards[e["choice"]],
                        stop=e["stop_reason"],
                    )
                )
            model.learn(tr)
            if "replayed_execution" in e:
                model.learn(history[e["replayed_execution"] - 1], replay_rng=replay_rng)
            history.append(tr)
    assert (model.examples, model.updates, len(entries)) == (
        meta["world_model_training_examples"],
        meta["world_model_updates"],
        full["entries"],
    )
    info = dict(
        horizon=horizon,
        **{
            k: full[k]
            for k in (
                "seed",
                "executions",
                "first_clear",
                "stop",
                "best_return",
                "actions",
                "wall_seconds",
                "imagined",
                "imagined_actions",
                "entries",
                "level2_actions",
                "entries_within_horizon",
                "positive_forecasts",
                "correct_positive_forecasts",
                "replays",
            )
        },
        scored_candidates=forecast_totals["candidates"],
        positive_candidates=forecast_totals["positive_candidates"],
        entries_within_forecast_length=sum(e["within_chosen_length"] for e in entries),
        same_step_reward_hits=sum(e["predicted_at_first_reward"] for e in entries),
        level2_steps_within_forecast=sum(e["overlap_level2_actions"] for e in entries),
    )
    drift = [
        dict(
            horizon=horizon,
            seed=seed,
            cohort=cohort,
            step=t,
            **{k: c[k] for k in METRICS},
        )
        for (cohort, t), c in sorted(counts.items())
    ]
    result = dict(
        run=info,
        drift=drift,
        entries=entries,
        winner=winner,
        blocks=[
            dict(horizon=horizon, seed=seed, block_end=end, **c)
            for end, c in sorted(blocks.items())
        ],
    )
    directory = root / "diagnostics"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"h{horizon}_seed{seed}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(path)
    print(
        f"Checked horizon {horizon}, seed {seed}, {len(history)} selected forecasts.",
        flush=True,
    )


def plot_agreement(pooled, blocks, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 4), sharey=True, layout="constrained"
    )
    reference = [pooled[25, "same_real_100", t] for t in STEPS]
    for field, label, color in (
        ("one_step_observation_match", "Observation given real history", "#216e67"),
        ("observation_match", "Observation in imagination", "#be632c"),
        ("prefix_match", "Whole trace correct so far", "#405580"),
    ):
        left.plot(
            STEPS,
            [r[field] / r["eligible"] for r in reference],
            marker="o",
            label=label,
            color=color,
            markersize=4,
        )
    left.axvline(25, linestyle=":", linewidth=1, color="0.4")
    left.set(
        title="Extend the 25-action control offline",
        xlabel="Action from reset",
        ylabel="Agreement with the real execution",
        xticks=[1, 10, 25, 50, 75, 100],
    )
    left.legend(fontsize=8, frameon=False, loc="center right")
    for horizon, color, marker in zip(
        HORIZONS, ("#405580", "#be632c", "#216e67"), ("o", "s", "^"), strict=True
    ):
        ends = list(range(25, 101, 25))
        vals = [
            blocks[horizon, t]["observation_matches"] / blocks[horizon, t]["real_steps"]
            for t in ends
        ]
        cutoff = ends.index(horizon) + 1
        right.plot(
            ends[:cutoff],
            vals[:cutoff],
            color=color,
            marker=marker,
            label=f"Search horizon {horizon}",
        )
        right.plot(
            ends[cutoff - 1 :],
            vals[cutoff - 1 :],
            color=color,
            marker=marker,
            linestyle=":",
            markerfacecolor="white",
        )
        right.scatter(
            ends[:cutoff], vals[:cutoff], color=color, marker=marker, zorder=3, s=23
        )
    right.set(
        title="Observation agreement by search horizon",
        xlabel="Real action block",
        xticks=ends,
        xticklabels=["1–25", "26–50", "51–75", "76–100"],
    )
    right.legend(fontsize=8, frameon=False, loc="lower left")
    for ax in (left, right):
        ax.set_ylim(-0.035, 1.04)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def summarize(args):
    runs, drift, entries, winners = [], [], [], []
    pooled = defaultdict(Counter)
    blocks = defaultdict(Counter)
    for horizon in HORIZONS:
        for seed in range(5):
            saved = json.loads(
                (args.root / "diagnostics" / f"h{horizon}_seed{seed}.json").read_text()
            )
            r = saved["run"]
            assert (r["horizon"], r["seed"]) == (horizon, seed)
            runs.append(r)
            entries.extend(saved["entries"])
            if saved["winner"]:
                winners.append(
                    (
                        dict(variant=f"full_replay_h{horizon}", seed=seed),
                        saved["winner"],
                    )
                )
            for row in saved["drift"]:
                drift.append(row)
                pooled[horizon, row["cohort"], row["step"]].update(
                    {k: row[k] for k in METRICS}
                )
            for row in saved["blocks"]:
                blocks[horizon, row["block_end"]].update(
                    {
                        k: v
                        for k, v in row.items()
                        if k not in ("horizon", "seed", "block_end")
                    }
                )
    verified = verify_winners(winners, args.source, args.upstream)
    (args.root / "verified_winners.json").write_text(
        json.dumps(verified, indent=2) + "\n"
    )
    write_csv(args.root / "per_seed.csv", runs)
    write_csv(args.root / "drift_per_seed.csv", drift)
    write_csv(
        args.root / "drift.csv",
        [
            dict(horizon=h, cohort=c, step=t, **v)
            for (h, c, t), v in sorted(pooled.items())
        ],
    )
    write_csv(
        args.root / "drift_blocks.csv",
        [dict(horizon=h, block_end=end, **v) for (h, end), v in sorted(blocks.items())],
    )
    if entries:
        write_csv(args.root / "entries.csv", entries)
    success = []
    for horizon in HORIZONS:
        group = [r for r in runs if r["horizon"] == horizon]
        for n in (512, 1024, 2048, 3072, 4096):
            solved = sum(
                r["first_clear"] is not None and r["first_clear"] <= n for r in group
            )
            lo, hi = wilson(solved, len(group))
            success.append(
                dict(
                    horizon=horizon,
                    budget=n,
                    seeds=len(group),
                    clears=solved,
                    ci95_low=lo,
                    ci95_high=hi,
                )
            )
    write_csv(args.root / "success_by_budget.csv", success)
    plot_agreement(pooled, blocks, args.root / "forecast_agreement.png")
    print(f"Verified {len(verified)} winners across {len(runs)} runs.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--control", type=Path, default=CONTROL)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument(
        "--source",
        type=Path,
        help="Pinned LS20 source to verify solutions when summarizing",
    )
    p.add_argument(
        "--horizons", nargs="+", type=int, choices=HORIZONS, default=HORIZONS
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        if args.source is None:
            p.error("--summarize requires --source")
        summarize(args)
        return
    jobs = [
        (args.root, args.control, args.upstream, h, s)
        for h in args.horizons
        for s in args.seeds
    ]
    if args.workers == 1:
        one_thread()
        for job in jobs:
            diagnose(job)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=one_thread
        ) as pool:
            list(pool.map(diagnose, jobs))


if __name__ == "__main__":
    main()
