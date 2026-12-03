"""Measure what frozen and trained generators produce before any candidate ranking."""

import argparse
import gzip
import json
from itertools import islice
from pathlib import Path

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .ablation import DEST
from .environment import Task, load_game, make_dsl
from .exploration import (
    DEPLOYMENTS_PER_BATCH,
    FAMILIES,
    PREFIX,
    WARMUP,
    construction_advantages,
)
from .scale import DEST as ARCHIVE, ScreenRecorder
from .trace_diagnosis import landmarks


CHECKPOINT = 512
PROBES = 256
PROBE_BATCH = 16


def reconstruct(grammar, learner, seed):
    with gzip.open(
        ARCHIVE / "runs" / f"learned_disagreement_{seed}.jsonl.gz", "rt"
    ) as file:
        events = [json.loads(line) for line in islice(file, CHECKPOINT + 1)]
    assert len(events) == CHECKPOINT + 1
    torch.manual_seed(seed)
    model = learner.ActorCritic(len(grammar.templates), CONFIG)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    samples = torch.Generator().manual_seed(seed)
    updates = 0
    for start in range(0, CHECKPOINT, DEPLOYMENTS_PER_BATCH):
        pool = FAMILIES * 2
        batch = learner.sample(
            model, grammar, DEPLOYMENTS_PER_BATCH * pool, samples, paired_prefix=PREFIX
        )
        returns = []
        for j, e in enumerate(events[start : start + DEPLOYMENTS_PER_BATCH]):
            actual = batch.programs[j * pool + e["choice"]]
            assert (
                grammar.dsl.parse_node_to_str(actual) == e["program"]
                and e["updates"] == updates
            )
            returns.extend(e["imagined_scores"])
        if start + DEPLOYMENTS_PER_BATCH > WARMUP:
            advantages = construction_advantages(batch, returns)
            learner.update(
                model, optimizer, batch, advantages, None, "reinforce", CONFIG
            )
            updates += 1
    # Check the first choice in the next actual batch, after the last update.
    next_batch = learner.sample(
        model, grammar, DEPLOYMENTS_PER_BATCH * pool, samples, paired_prefix=PREFIX
    )
    e = events[-1]
    assert updates == e["updates"]
    assert (
        grammar.dsl.parse_node_to_str(next_batch.programs[e["choice"]]) == e["program"]
    )
    return model


def probe(model, grammar, learner, game, seed):
    recorder = ScreenRecorder(game)
    task = Task(recorder, grammar.dsl)
    for start in range(0, PROBES, PROBE_BATCH):
        # Match sampling randomness between the two policies within each batch.
        rng = torch.Generator().manual_seed(180023 + PROBES * seed + start)
        batch = learner.sample(model, grammar, PROBE_BATCH, rng)
        for program in batch.programs:
            task.evaluate_program(program)
            task.events[-1].update(landmarks(recorder.paths[-1]))
    return task.events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    args = parser.parse_args()
    out = DEST / "generator_probes"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    game = load_game(args.source)
    with release(args.upstream):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        grammar = Grammar(make_dsl(), CONFIG)
        for seed in args.seeds:
            learned = reconstruct(grammar, learner, seed)
            torch.manual_seed(seed)
            frozen = learner.ActorCritic(len(grammar.templates), CONFIG)
            for name, policy in [("learned", learned), ("frozen", frozen)]:
                events = probe(policy, grammar, learner, game, seed)
                with gzip.open(out / f"{name}_{seed}.jsonl.gz", "wt") as file:
                    for event in events:
                        file.write(json.dumps(event, separators=(",", ":")) + "\n")
            print(
                f"Verified generator checkpoint and evaluated {2 * PROBES} probes for seed {seed}",
                flush=True,
            )


if __name__ == "__main__":
    main()
