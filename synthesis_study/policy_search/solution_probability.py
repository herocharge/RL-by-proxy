"""Estimate four-start solution probabilities using fresh draws from the frozen policy."""

import argparse
import copy
import gzip
import json
from collections import Counter

import numpy as np
import torch

from synthesis_study.upstream import release
from .study import CONFIG, OUTPUT, save


DRAWS = 65_536
DRAW_SEED = 20_261_201
BATCH = 128
COMMON_UPDATE = 10
RESAMPLES = 20_000
BOOTSTRAP_SEED = 613
DEST = OUTPUT / "solution_probability"


def reconstruct(grammar, learner, seed, source=OUTPUT):
    with gzip.open(source / "runs" / f"a2c_{seed}.jsonl.gz", "rt") as handle:
        events = [json.loads(line) for line in handle]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    policy = learner.ActorCritic(len(grammar.templates), CONFIG)
    optimizer = torch.optim.Adam(policy.parameters(), lr=CONFIG["learning_rate"])
    width = CONFIG["batch_programs"]
    common = None
    for offset in range(0, len(events), width):
        update = offset // width
        if update == COMMON_UPDATE:
            common = copy.deepcopy(policy).eval()
        batch = learner.sample(policy, grammar, width, generator)
        block = events[offset : offset + width]
        for program, event in zip(batch.programs, block):
            assert event["updates"] == update
            assert grammar.dsl.parse_node_to_str(program) == event["program"]
        if offset + len(block) == len(events):
            if source == OUTPUT:
                assert common is not None and all(r == 1 for r in block[-1]["returns"])
            elif common is None:
                common = copy.deepcopy(policy).eval()
            return common, policy.eval(), update, len(events)
        returns = torch.tensor(
            [np.mean(e["returns"]) for e in block], dtype=torch.float32
        )
        adv, target = learner.advantages(batch, returns, "a2c", 0.0, CONFIG)
        learner.update(policy, optimizer, batch, adv, target, "a2c", CONFIG)
    raise ValueError("Archive contains no programs")


@torch.no_grad()
def log_probability(policy, batch, indices):
    choices = batch.choices[indices]
    previous = torch.cat(
        [torch.full_like(choices[:, :1], policy.bos), choices[:, :-1]], dim=1
    )
    logits = policy(previous)[0] + batch.priors[indices]
    logp = logits.log_softmax(-1).gather(-1, choices.unsqueeze(-1)).squeeze(-1)
    return logp.masked_fill(~batch.active[indices], 0).double().sum(dim=1)


def weigh_successes(grammar, frozen, models, batch, indices, offset):
    base = log_probability(frozen, batch, indices)
    sampled = batch.old_logp[indices].masked_fill(~batch.active[indices], 0)
    torch.testing.assert_close(base, sampled.double().sum(dim=1), rtol=0, atol=1e-5)
    ratios = torch.stack(
        [(log_probability(model, batch, indices) - base).exp() for model in models],
        dim=1,
    ).tolist()
    return [
        dict(
            draw=offset + i + 1,
            program=grammar.dsl.parse_node_to_str(batch.programs[i]),
            weights=w,
        )
        for i, w in zip(indices, ratios)
    ]


def evaluate(grammar, tasks, learner, frozen, models):
    generator = torch.Generator().manual_seed(DRAW_SEED)
    cache = {}
    calls = Counter()
    successes = []
    for offset in range(0, DRAWS, BATCH):
        batch = learner.sample(frozen, grammar, min(BATCH, DRAWS - offset), generator)
        indices = []
        for i, program in enumerate(batch.programs):
            text = grammar.dsl.parse_node_to_str(program)
            if text not in cache:
                # Evaluate the long climb first. A single failure disproves all-start success.
                for start in (1, 0, 2, 3):
                    calls[start] += 1
                    if tasks[start].evaluate_program(program) != 1:
                        cache[text] = False
                        break
                else:
                    cache[text] = True
            if cache[text]:
                indices.append(i)
        if indices:
            successes.extend(
                weigh_successes(grammar, frozen, models, batch, indices, offset)
            )
    cost = dict(
        draws=DRAWS,
        draw_seed=DRAW_SEED,
        batch_size=BATCH,
        successes=len(successes),
        distinct_programs=len(cache),
        distinct_solutions=sum(cache.values()),
        cache_hits=DRAWS - len(cache),
        real_executions=sum(calls.values()),
        calls_by_start=dict(calls),
    )
    return successes, cost


def summarize(
    successes,
    updates,
    lengths,
    checkpoints=("update_10", "at_discovery"),
    count_field="original_programs_at_discovery",
):
    seeds = CONFIG["seeds"]
    # One row per successful draw, including repeats. All other contributions are zero.
    weights = np.array([s["weights"] for s in successes]).reshape(-1, len(seeds), 2)
    n = len(weights)
    rates = weights.sum(axis=0) / DRAWS
    frozen = n / DRAWS
    per_seed = []
    for i, seed in enumerate(seeds):
        for j, name in enumerate(checkpoints):
            per_seed.append(
                dict(
                    seed=seed,
                    checkpoint=name,
                    updates=(min(COMMON_UPDATE, updates[i]), updates[i])[j],
                    **{count_field: lengths[i]},
                    frozen_probability=frozen,
                    a2c_probability=rates[i, j],
                    relative_change=rates[i, j] / frozen - 1,
                )
            )

    # Crossed bootstrap: use the same resampled held-out programs for every seed and
    # both checkpoints. Collapse the identical zero contributions into one category.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    group_p = np.r_[np.ones(n), DRAWS - n] / DRAWS
    draws = rng.multinomial(DRAWS, group_p, size=RESAMPLES)[:, :n]
    seed_counts = rng.multinomial(
        len(seeds), np.full(len(seeds), 1 / len(seeds)), size=RESAMPLES
    )
    bootstrap_rates = np.einsum(
        "bs,sic,bi->bc", draws, weights, seed_counts, optimize=True
    ) / (DRAWS * len(seeds))
    bootstrap_frozen = draws.sum(axis=1, keepdims=True) / DRAWS
    seed_relative_changes = (
        draws @ weights.reshape(n, -1) / draws.sum(axis=1, keepdims=True) - 1
    )
    per_seed_intervals = np.quantile(seed_relative_changes, [0.025, 0.975], axis=0)
    for i, row in enumerate(per_seed):
        row["relative_change_low"], row["relative_change_high"] = per_seed_intervals[
            :, i
        ]
    change = rates.mean(axis=0) - frozen
    summary = []
    for j, name in enumerate(checkpoints):
        row = dict(
            checkpoint=name,
            seeds=len(seeds),
            higher=int(sum(rates[:, j] > frozen)),
            frozen_probability=frozen,
            a2c_probability=rates[:, j].mean(),
            difference=change[j],
            relative_change=change[j] / frozen,
        )
        for metric, values in (
            ("difference", (bootstrap_rates - bootstrap_frozen)[:, j]),
            ("relative_change", (bootstrap_rates / bootstrap_frozen - 1)[:, j]),
        ):
            row[metric + "_low"], row[metric + "_high"] = np.quantile(
                values, [0.025, 0.975]
            )
        summary.append(row)
    return per_seed, summary


def plot(rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(6.7, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.axvline(0, color="0.55", linewidth=1)
    for checkpoint, label, color, marker, offset in (
        ("update_10", "After 10 updates", "#98631e", "s", -0.14),
        ("at_discovery", "At first solution", "#126282", "o", 0.14),
    ):
        group = [r for r in rows if r["checkpoint"] == checkpoint]
        x = np.array([r["relative_change"] for r in group])
        lo = np.array([r["relative_change_low"] for r in group])
        hi = np.array([r["relative_change_high"] for r in group])
        y = np.array([r["seed"] for r in group]) + offset
        axis.errorbar(
            x,
            y,
            xerr=[x - lo, hi - x],
            fmt=marker,
            ms=4,
            lw=1,
            capsize=2,
            color=color,
            label=label,
        )
    axis.set(
        yticks=CONFIG["seeds"],
        ylabel="Training seed",
        xlabel="Relative change in four-start solution probability vs. frozen",
    )
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.invert_yaxis()
    axis.spines[["right", "top"]].set_visible(False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False)
    figure.savefig(DEST / "per_seed.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with release(args.upstream) as (_, _, configs):
        from prog_policies.karel import KarelDSL
        from prog_policies.karel_tasks import get_task_cls
        from . import learner
        from .grammar import Grammar

        task = next(c for c in configs if c["task_cls_name"] == CONFIG["task"])
        grammar = Grammar(KarelDSL(), CONFIG)
        tasks = {
            s: get_task_cls(CONFIG["task"])(task["env_args"], s)
            for s in CONFIG["starts"]
        }
        models, updates, lengths = [], [], []
        for seed in CONFIG["seeds"]:
            common, final, update, length = reconstruct(grammar, learner, seed)
            models.extend((common, final))
            updates.append(update)
            lengths.append(length)
        torch.manual_seed(DRAW_SEED)
        frozen = learner.ActorCritic(len(grammar.templates), CONFIG).eval()
        successes, cost = evaluate(grammar, tasks, learner, frozen, models)
    rows, summary = summarize(successes, updates, lengths)
    DEST.mkdir(parents=True, exist_ok=True)
    save(rows, DEST / "per_seed.csv")
    save(summary, DEST / "summary.csv")
    plot(rows)
    cost.update(
        reconstructed_programs=sum(lengths),
        bootstrap_resamples=RESAMPLES,
        bootstrap_seed=BOOTSTRAP_SEED,
        weight_columns=[
            f"seed_{s}_{c}"
            for s in CONFIG["seeds"]
            for c in ("update_10", "at_discovery")
        ],
    )
    (DEST / "accounting.json").write_text(json.dumps(cost, indent=2) + "\n")
    with gzip.open(DEST / "successful_draws.jsonl.gz", "wt") as handle:
        for record in successes:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    print(json.dumps(cost))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
