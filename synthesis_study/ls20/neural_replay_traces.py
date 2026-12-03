"""Inspect saved LS20 traces and reconstruct decision-time neural forecasts without running the game."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import torch

from ..upstream import release
from .environment import make_dsl
from .exploration_model import Rollout
from .level_two_summary import read
from .neural_dynamics import NeuralEnsemble
from .proposal_ablation import DEST as CONTROL, NEURAL_REPLAY_WINDOWS
from .trace_diagnosis import write_csv


def learn_and_count(model, trace, jump, replay_rng, source, seen, counts):
    # Reproduce the draw only for rewarding traces, without advancing the training RNG.
    if jump is not None:
        draw = random.Random(0)
        draw.setstate((model.replay_sample if replay_rng else model.sample).getstate())
    before = model.updates
    model.learn(trace, replay_rng=replay_rng)
    members = model.updates - before
    if jump is None or members == 0:
        return
    sampled = draw.sample(range(len(trace)), min(64, len(trace)))
    suffix = [i for i in sampled if i >= jump]  # zero-based; jump is one-based
    seen.update((source, i) for i in suffix)
    prefix = "replay" if replay_rng else "fresh"
    counts[f"{prefix}_level2_draws"] += len(suffix)
    counts[f"{prefix}_level2_member_examples"] += members * len(suffix)
    counts[f"{prefix}_first_rewards_sampled"] += jump - 1 in sampled


def imagined_steps(dsl, model, event, horizon, *, extend_to=None):
    env = Rollout(model, max(horizon, extend_to or horizon))
    steps = []
    recorded_score = recorded_reward = 0.0
    program = dsl.parse_str_to_node(event["program"])
    for node in program.run_generator(env):
        previous = steps[-1][2] if steps else 0
        steps.append((node.name, env.obs, env.value, env.value - previous))
        if env.steps <= horizon:
            recorded_score = env.value + env.bonus
            recorded_reward = env.value
        if env.done:
            break
    k = event["choice"]
    assert (min(len(steps), horizon), recorded_reward, recorded_score) == (
        event["imagined_lengths"][k],
        event["imagined_rewards"][k],
        event["imagined_scores"][k],
    )
    return steps


def run_archive(job):
    path, grammar = job
    meta = json.loads(path.read_text())
    name, seed = meta["variant"], meta["seed"]
    model = NeuralEnsemble(seed + 907)
    replay_rng = random.Random(seed + 43711)
    history, entries, examples = [], [], []
    counts = Counter()
    training_steps = set()
    # Uniform reference sample per method over all seed/execution pairs.
    reference = random.Random(703).randrange(5 * 4096)
    with release(grammar):
        dsl = make_dsl()
        for e in read(path.with_suffix(".jsonl.gz")):
            n, tr = e["execution"], e["trace"]
            jumps = [i for i, t in enumerate(tr, 1) if t[3]]
            assert len(jumps) <= 1 and not e["success"]
            jump = jumps[0] if jumps else None
            counts["real_actions"] += len(tr)
            counts["imagined_candidates"] += len(e["imagined_rewards"])
            counts["positive_candidate_forecasts"] += sum(
                r > 0 for r in e["imagined_rewards"]
            )
            counts["positive_selected_forecasts"] += (
                e["imagined_rewards"][e["choice"]] > 0
            )
            counts["real_programs_with_sensors"] += "changedColor" in e["program"]
            if jump is not None or seed * 4096 + n - 1 == reference:
                imagined = imagined_steps(dsl, model, e, meta["horizon"])
                row = dict(
                    method=name,
                    seed=seed,
                    execution=n,
                    first_reward_action=jump,
                    real_actions=len(tr),
                    level2_actions=len(tr) - jump if jump else 0,
                    imagined_actions=len(imagined),
                    imagined_reward=e["imagined_rewards"][e["choice"]],
                    first_action_mismatch=next(
                        (
                            i
                            for i, (t, s) in enumerate(zip(tr, imagined), 1)
                            if t[1] != s[0]
                        ),
                        None,
                    ),
                    first_observation_mismatch=next(
                        (
                            i
                            for i, (t, s) in enumerate(zip(tr, imagined), 1)
                            if t[2] != s[1]
                        ),
                        None,
                    ),
                    uses_sensor="changedColor" in e["program"],
                    stop=e["stop_reason"],
                    program=e["program"],
                )
                if jump is not None:
                    entries.append(row)
                if seed * 4096 + n - 1 == reference:
                    examples.append(dict(sample="uniform_deployment", **row))
                if jump is not None and jump <= len(imagined):
                    for i, (t, s) in enumerate(zip(tr, imagined), 1):
                        examples.append(
                            dict(
                                sample="within_horizon_step",
                                method=name,
                                seed=seed,
                                execution=n,
                                step=i,
                                real_action=t[1],
                                imagined_action=s[0],
                                real_next_mask=t[2],
                                imagined_next_mask=s[1],
                                real_reward=t[3],
                                imagined_reward=s[3],
                            )
                        )
            learn_and_count(model, tr, jump, None, n, training_steps, counts)
            if "replayed_execution" in e:
                old = e["replayed_execution"]
                prior, prior_jump = history[old - 1]
                counts["trace_replays"] += 1
                if prior_jump is not None:
                    counts["replays_with_level2"] += 1
                    counts["level2_actions_in_replayed_traces"] += (
                        len(prior) - prior_jump
                    )
                learn_and_count(
                    model, prior, prior_jump, replay_rng, old, training_steps, counts
                )
            history.append((tr, jump))
    assert (
        len(history),
        len(entries),
        counts["real_actions"],
        model.examples,
        model.updates,
        counts["imagined_candidates"],
    ) == (
        meta["executions"],
        meta["level2_entries"],
        meta["actions"],
        meta["world_model_training_examples"],
        meta["world_model_updates"],
        meta["imagined"],
    )
    counts["unique_level2_steps_sampled"] = len(training_steps)
    fields = (
        "imagined_candidates",
        "positive_candidate_forecasts",
        "positive_selected_forecasts",
        "real_actions",
        "real_programs_with_sensors",
        "trace_replays",
        "replays_with_level2",
        "level2_actions_in_replayed_traces",
        "fresh_level2_draws",
        "replay_level2_draws",
        "unique_level2_steps_sampled",
        "fresh_level2_member_examples",
        "replay_level2_member_examples",
        "fresh_first_rewards_sampled",
        "replay_first_rewards_sampled",
    )
    return (
        dict(
            method=name,
            seed=seed,
            executions=len(history),
            level2_entries=len(entries),
            level2_actions=sum(e["level2_actions"] for e in entries),
            **{k: counts[k] for k in fields},
        ),
        entries,
        examples,
    )


def one_thread():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def plot_timelines(entries, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    methods = {
        "neural_model": "No replay",
        "neural_full_replay": "Full history",
        "neural_recent_replay": "Recent history",
    }
    sizes = [sum(r["method"] == name for r in entries) for name in methods]
    fig, axes = plt.subplots(
        3, 1, sharex=True, figsize=(8, 5.5), height_ratios=sizes, layout="constrained"
    )
    for ax, (method, label), size in zip(axes, methods.items(), sizes, strict=True):
        ax.axvspan(0, 25, color="#e4eaf0")
        runs = sorted(
            (r for r in entries if r["method"] == method),
            key=lambda r: r["first_reward_action"],
        )
        for i, r in enumerate(runs):
            j, end = r["first_reward_action"], r["real_actions"]
            ax.hlines(i, 0, j, color="#a6afb9", linewidth=1.5)
            ax.hlines(i, j, end, color="#00736b", linewidth=2)
            ax.scatter(j, i, s=11, color="#00736b", zorder=3)
            ax.scatter(
                end,
                i,
                s=15,
                marker="x" if r["stop"] == "game_over" else "o",
                c="#883b21" if r["stop"] == "game_over" else "#283647",
                linewidths=1,
            )
        ax.set_ylim(size - 0.4, -0.6)
        ax.set_yticks([])
        ax.set_ylabel(
            f"{label}\n{size} programs", rotation=0, ha="right", va="center", labelpad=9
        )
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[-1].set(
        xlabel="Real action number from the original reset",
        xlim=(0, 220),
        xticks=[0, 25, 50, 75, 100, 125, 150, 175, 200],
    )
    fig.suptitle("All 34 programs that reached level 2", fontsize=15)
    fig.legend(
        handles=[
            Patch(color="#e4eaf0", label="25-action imagination window"),
            Line2D([], [], color="#00736b", label="Actions on level 2"),
            Line2D(
                [], [], color="#883b21", marker="x", linestyle="none", label="Game over"
            ),
            Line2D(
                [],
                [],
                color="#283647",
                marker="o",
                linestyle="none",
                label="Program ended",
            ),
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=CONTROL.parent / "ls20_neural_replay")
    p.add_argument("--control-root", type=Path, default=CONTROL)
    p.add_argument("--upstream", type=Path, required=True)
    a = p.parse_args()
    arms = {
        "neural_model": a.control_root,
        **dict.fromkeys(NEURAL_REPLAY_WINDOWS, a.root),
    }
    jobs = [
        (root / "runs" / f"{name}_{s}.json", a.upstream)
        for name, root in arms.items()
        for s in range(5)
    ]
    rows, entries, samples = [], [], []
    with ProcessPoolExecutor(max_workers=3, initializer=one_thread) as pool:
        for row, group, sampled in pool.map(run_archive, jobs):
            rows.append(row)
            entries.extend(group)
            samples.extend(sampled)
    for name in arms:
        group = [r for r in entries if r["method"] == name]
        samples.append(
            dict(sample="uniform_level2_entry", **random.Random(703).choice(group))
        )
    out = a.root / "trace_diagnosis"
    out.mkdir(exist_ok=True)
    write_csv(out / "per_seed.csv", rows)
    write_csv(out / "level2_programs.csv", entries)
    (out / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")
    plot_timelines(entries, out / "level2_timelines.png")
    print(
        f"Checked {sum(r['executions'] for r in rows):,} executions and reconstructed all {len(entries)} entry forecasts."
    )


if __name__ == "__main__":
    main()
