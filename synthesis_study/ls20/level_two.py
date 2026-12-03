"""One program from the fixed LS20 reset, with +1 reward per level completed."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from ..policy_search.study import CONFIG, run as run_policy
from ..upstream import release
from .environment import Task, load_game, make_dsl
from .exploration import Settings, run
from .study import DEST as LEVEL_ONE


DEST = LEVEL_ONE.parent / "ls20_level_two"
CAP = 2048
METHODS = {
    "a2c": ("a2c", Settings()),
    "reward_only": ("predicted_reward", Settings(history_length=4)),
    "frozen_length": ("frozen_length_reward", Settings()),
    "learned_length": ("learned_length_reward", Settings()),
    "disagreement2": ("learned_disagreement", Settings()),
    "disagreement4": ("learned_disagreement", Settings(history_length=4)),
}


def experiment(game, grammar, learner, name, seed, dest, *, cap=CAP, task=None):
    method, settings = METHODS[name]
    if task is None:
        task = Task(game, grammar.dsl, target_level=2)
    if name == "a2c":
        cfg = dict(CONFIG, seconds=float("inf"), execution_cap=cap)
        row, samples = run_policy(
            grammar, [task], method, seed, cfg, learner, success_return=2
        )
        events = task.events
        for e, sample in zip(events, samples, strict=True):
            assert sample["returns"] == [sum(t[3] for t in e["trace"])]
            e["updates"] = sample["updates"]
        summary = dict(
            executions=row["real"],
            first=row["first"],
            seconds=row["wall_seconds"],
            updates=row["updates"],
            actions=sum(len(e["trace"]) for e in events),
            imagined=0,
        )
    else:
        events, summary = run(
            game,
            grammar,
            learner,
            method,
            seed,
            cap,
            25,
            settings,
            target_level=2,
            task=task,
        )
    summary.update(variant=name, seed=seed, cap=cap)
    path = dest / f"{name}_{seed}.jsonl.gz"
    with gzip.open(path.with_suffix(".tmp"), "wt") as file:
        for event in events:
            file.write(json.dumps(event, separators=(",", ":")) + "\n")
    path.with_suffix(".tmp").replace(path)
    summary_path = path.with_suffix("").with_suffix(".json")
    tmp_summary = summary_path.with_suffix(".tmp")
    tmp_summary.write_text(json.dumps(summary) + "\n")
    tmp_summary.replace(summary_path)
    print(name, seed, summary["executions"], summary["first"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    game = load_game(args.source)
    dest = DEST / "runs"
    dest.mkdir(parents=True, exist_ok=True)
    with release(args.upstream):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        grammar = Grammar(make_dsl(), CONFIG)
        for seed in args.seeds:
            for i in range(len(args.methods)):
                name = args.methods[(i + seed) % len(args.methods)]
                experiment(game, grammar, learner, name, seed, dest)


if __name__ == "__main__":
    main()
