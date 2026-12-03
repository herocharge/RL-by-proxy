"""Recover historical candidate texts from recorded optimizer updates, without the game."""

import argparse
import gzip
import json
from pathlib import Path
import random

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import make_dsl
from .exploration import (
    DEPLOYMENTS_PER_BATCH,
    PREFIX,
    WARMUP,
    choose,
    construction_advantages,
)
from .level_two import METHODS
from .level_two_summary import read


def recover(summary, output):
    from ..policy_search import learner
    from ..policy_search.grammar import Grammar

    meta = json.loads(summary.read_text())
    assert meta["variant"] == "disagreement4" and meta["cap"] is None
    settings = METHODS[meta["variant"]][1]
    seed = meta["seed"]
    torch.manual_seed(seed)
    draws = torch.Generator().manual_seed(seed)
    ties = random.Random(seed + 101)
    grammar = Grammar(make_dsl(), CONFIG)
    actor = learner.ActorCritic(
        len(grammar.templates), dict(CONFIG, hidden=settings.hidden)
    )
    optimizer = torch.optim.Adam(actor.parameters(), lr=CONFIG["learning_rate"])
    events = read(summary.with_suffix(".jsonl.gz"))
    width = settings.families * settings.completions
    updates = verified = slots = 0
    with gzip.open(output, "wt", compresslevel=1) as stream:
        while verified < meta["executions"]:
            batch = learner.sample(
                actor,
                grammar,
                DEPLOYMENTS_PER_BATCH * width,
                draws,
                paired_prefix=PREFIX,
                siblings=settings.completions,
            )
            scores = []
            for pos in range(min(DEPLOYMENTS_PER_BATCH, meta["executions"] - verified)):
                event = next(events)
                chosen = choose(
                    event["imagined_scores"] if verified >= WARMUP else [0] * width,
                    ties,
                    settings.completions,
                )
                verified += 1
                assert (verified, updates, chosen) == (
                    event["execution"],
                    event["updates"],
                    event["choice"],
                )
                texts = [
                    grammar.dsl.parse_node_to_str(p)
                    for p in batch.programs[pos * width : (pos + 1) * width]
                ]
                assert texts[chosen] == event["program"], verified
                stream.write(json.dumps(texts, separators=(",", ":")) + "\n")
                scores.extend(event["imagined_scores"])
                slots += width
            if verified > WARMUP and verified < meta["executions"]:
                advantages = construction_advantages(
                    batch, scores, settings.families, settings.completions
                )
                learner.update(
                    actor, optimizer, batch, advantages, None, "reinforce", CONFIG
                )
                updates += 1
            if verified % 4096 == 0:
                print(f"Matched {verified} archived decisions", flush=True)
    assert next(events, None) is None
    assert (updates, slots) == (meta["updates"], meta["imagined"])
    print(
        f"Matched {verified} decisions, {updates} updates and {slots} candidate slots",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument(
        "output", type=Path, help="Temporary gzip file of the recovered pools"
    )
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with release(args.upstream):
        recover(args.summary, args.output)
