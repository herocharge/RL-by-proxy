"""Execute fresh unranked draws from two paired reconstructed constructors."""

import argparse
import gzip
from itertools import islice
import json
from pathlib import Path

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import Task, load_game, make_dsl
from .exploration import DEPLOYMENTS_PER_BATCH, PREFIX, WARMUP, construction_advantages
from .level_two_summary import read
from .proposal_ablation import DEST, RewardedPrograms
from .trace_diagnosis import write_csv


def reconstruct(grammar, learner, root, method, seed, checkpoint):
    torch.manual_seed(seed)
    draws = torch.Generator().manual_seed(seed)
    actor = learner.ActorCritic(len(grammar.templates), CONFIG)
    optimizer = torch.optim.Adam(actor.parameters(), lr=CONFIG["learning_rate"])
    memory = RewardedPrograms(seed) if method == "rewarded_programs" else None
    history = read(root / "runs" / f"{method}_{seed}.jsonl.gz")
    past = set()
    updates = 0
    for start in range(0, checkpoint, DEPLOYMENTS_PER_BATCH):
        batch = learner.sample(
            actor, grammar, 128, draws, paired_prefix=PREFIX, siblings=2
        )
        scores = []
        for pos, e in enumerate(islice(history, DEPLOYMENTS_PER_BATCH)):
            idx = 16 * pos + e["choice"]
            assert (grammar.dsl.parse_node_to_str(batch.programs[idx]), updates) == (
                e["program"],
                e["updates"],
            )
            past.add(e["program"])
            scores.extend(e["imagined_scores"])
            if memory is not None:
                memory.observe(e["program"], sum(t[3] for t in e["trace"]), batch, idx)
        assert len(scores) == 128
        if start + DEPLOYMENTS_PER_BATCH > WARMUP:
            adv = construction_advantages(batch, scores)
            extra = memory.loss(actor) if memory is not None else None
            learner.update(
                actor,
                optimizer,
                batch,
                adv,
                None,
                "reinforce",
                CONFIG,
                auxiliary_loss=extra,
            )
            updates += 1
    # The next recorded decision proves that the checkpoint update happened.
    nxt = next(history)
    assert updates == nxt["updates"]
    peek = learner.sample(actor, grammar, 128, draws, paired_prefix=PREFIX, siblings=2)
    assert grammar.dsl.parse_node_to_str(peek.programs[nxt["choice"]]) == nxt["program"]
    return actor, past


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEST)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    a = p.parse_args()
    out = a.root / "probes"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    game = load_game(a.source)
    with release(a.upstream):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        grammar = Grammar(make_dsl(), CONFIG)
        for seed in a.seeds:
            methods = ("control", "rewarded_programs")
            meta = [
                json.loads((a.root / "runs" / f"{name}_{seed}.json").read_text())
                for name in methods
            ]
            checkpoint = min(3072, *((m["executions"] - 1) // 8 * 8 for m in meta))
            rows = []
            for name in methods:
                actor, past = reconstruct(
                    grammar, learner, a.root, name, seed, checkpoint
                )
                task = Task(game, grammar.dsl, target_level=2, action_limit=None)
                draws = torch.Generator().manual_seed(seed + 41003)
                entries = clears = new_entries = 0
                paths = set()
                for _ in range(8):
                    batch = learner.sample(actor, grammar, 64, draws)
                    for program in batch.programs:
                        ret = task.evaluate_program(program)
                        event = task.events[-1]
                        entries += ret >= 1
                        clears += ret == 2
                        new_entries += ret >= 1 and event["program"] not in past
                        paths.add(bytes(int(t[1][-1]) for t in event["trace"]))
                with gzip.open(out / f"{name}_{seed}.jsonl.gz", "wt") as stream:
                    for e in task.events:
                        stream.write(json.dumps(e, separators=(",", ":")) + "\n")
                rows.append(
                    dict(
                        method=name,
                        seed=seed,
                        checkpoint=checkpoint,
                        executions=len(task.events),
                        entries=entries,
                        clears=clears,
                        entries_on_unseen_programs=new_entries,
                        unique_programs=len({e["program"] for e in task.events}),
                        unique_action_sequences=len(paths),
                        real_actions=sum(len(e["trace"]) for e in task.events),
                    )
                )
            write_csv(out / f"seed_{seed}.csv", rows)
            print("Unranked draws", seed, rows, flush=True)


if __name__ == "__main__":
    main()
