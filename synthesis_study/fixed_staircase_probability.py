"""Measure A2C's chance of sampling any single-staircase solution, without new executions."""

import argparse
import gzip
import json

import torch

from .fixed_staircase import DEST, TASK_SEED, save_rows
from .policy_search import solution_probability as diagnostic
from .policy_search.study import CONFIG
from .upstream import release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    # In the archived diagnostic every distinct program was run on task seed 1
    # first. Every program passing that case passed all four. Consequently its
    # saved successful draw IDs are exactly the successes on this one board.
    archived = json.loads((diagnostic.DEST / "accounting.json").read_text())
    assert archived["calls_by_start"][str(TASK_SEED)] == archived["distinct_programs"]
    assert archived["calls_by_start"]["0"] == archived["distinct_solutions"]
    assert (archived["draws"], archived["draw_seed"], archived["batch_size"]) == (
        diagnostic.DRAWS,
        diagnostic.DRAW_SEED,
        diagnostic.BATCH,
    )
    with gzip.open(diagnostic.DEST / "successful_draws.jsonl.gz", "rt") as handle:
        labels = {r["draw"]: r["program"] for r in map(json.loads, handle)}
    texts = set(labels.values())
    assert (
        len(texts) == archived["distinct_solutions"]
        and len(labels) == archived["successes"]
    )
    with release(args.upstream):
        from prog_policies.karel import KarelDSL
        from .policy_search import learner
        from .policy_search.grammar import Grammar

        grammar = Grammar(KarelDSL(), CONFIG)
        models, updates, lengths = [], [], []
        for seed in CONFIG["seeds"]:
            common, final, update, length = diagnostic.reconstruct(
                grammar, learner, seed, source=DEST
            )
            models.extend((common, final))
            updates.append(update)
            lengths.append(length)
        torch.manual_seed(diagnostic.DRAW_SEED)
        frozen = learner.ActorCritic(len(grammar.templates), CONFIG).eval()
        generator = torch.Generator().manual_seed(diagnostic.DRAW_SEED)
        successes = []
        for offset in range(0, diagnostic.DRAWS, diagnostic.BATCH):
            batch = learner.sample(frozen, grammar, diagnostic.BATCH, generator)
            indices = []
            for i, p in enumerate(batch.programs):
                text = grammar.dsl.parse_node_to_str(p)
                if text in texts:
                    assert labels[offset + i + 1] == text
                    indices.append(i)
            if indices:
                successes.extend(
                    diagnostic.weigh_successes(
                        grammar, frozen, models, batch, indices, offset
                    )
                )
    assert [s["draw"] for s in successes] == sorted(labels)
    checkpoints = ("up_to_10_updates", "last_evaluated_policy")
    rows, summary = diagnostic.summarize(
        successes, updates, lengths, checkpoints, "training_run_executions"
    )
    dest = DEST / "solution_probability"
    dest.mkdir(exist_ok=True)
    save_rows(dest / "per_seed.csv", rows)
    save_rows(dest / "summary.csv", summary)
    with gzip.open(dest / "successful_draws.jsonl.gz", "wt") as handle:
        for s in successes:
            handle.write(json.dumps(s, separators=(",", ":")) + "\n")
    weights = torch.tensor([s["weights"] for s in successes], dtype=torch.float64)
    accounting = dict(
        new_environment_executions=0,
        archived_draws=diagnostic.DRAWS,
        archived_successes=len(labels),
        verified_training_programs=sum(lengths),
        bootstrap_seed=diagnostic.BOOTSTRAP_SEED,
        bootstrap_replicates=diagnostic.RESAMPLES,
        min_success_weight_effective_sample_size=float(
            (weights.sum(0).square() / weights.square().sum(0)).min()
        ),
        weight_columns=[f"seed_{s}_{c}" for s in CONFIG["seeds"] for c in checkpoints],
    )
    (dest / "accounting.json").write_text(json.dumps(accounting, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
