"""Run one cold-start LS20 search with wall time as its only search budget."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import Task, load_game, make_dsl
from .exploration import run
from .level_two import DEST as PREVIOUS, METHODS


DEST = PREVIOUS.parent / "ls20_level_two_timed"


class ReportingTask(Task):
    def __init__(self, game, dsl):
        super().__init__(game, dsl, target_level=2, action_limit=None)
        self.entries = 0
        self.longest = 0

    def evaluate_program(self, program):
        reward = super().evaluate_program(program)
        self.entries += reward >= 1
        self.longest = max(self.longest, len(self.events[-1]["trace"]))
        if len(self.events) % 1024 == 0 or reward == 2:
            print(
                f"Executions {len(self.events)}, level-2 entries {self.entries}, longest program {self.longest} actions",
                flush=True,
            )
        return reward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("Time budget must be positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    game = load_game(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    with release(args.upstream):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        dsl = make_dsl()
        task = ReportingTask(game, dsl)
        method, settings = METHODS["disagreement4"]
        events, row = run(
            game,
            Grammar(dsl, CONFIG),
            learner,
            method,
            args.seed,
            None,
            25,
            settings,
            target_level=2,
            task=task,
            wall_seconds=args.seconds,
        )
    dest = args.out / f"disagreement4_{args.seed}_{args.seconds}s"
    row.update(
        variant="disagreement4",
        workers=1,
        torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),
        time_budget_seconds=args.seconds,
        real_action_limit=task.action_limit,
        level2_entries=task.entries,
        longest_execution=task.longest,
        stop_reasons=dict(Counter(e["stop_reason"] for e in events)),
        stop_reason="success" if row["first"] else "deadline",
    )
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as file:
        for e in events:
            file.write(json.dumps(e, separators=(",", ":")) + "\n")
    tmp.replace(dest.with_suffix(".jsonl.gz"))
    tmp.write_text(json.dumps(row, indent=2) + "\n")
    tmp.replace(dest.with_suffix(".json"))
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
