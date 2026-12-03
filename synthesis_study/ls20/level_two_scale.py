"""Extend deterministic level-two searches, replaying each seed's own training records."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import Task, load_game, make_dsl
from .level_two import DEST as ORIGINAL, METHODS, experiment
from .level_two_summary import read


DEST = ORIGINAL.parent / "ls20_level_two_scale"
BUDGETS = (4096, 8192)


class ContinuingTask(Task):
    def __init__(self, game, dsl, source, count):
        super().__init__(game, dsl, target_level=2)
        self.prior = read(source)
        self.count = count
        self.real_executions = 0

    def evaluate_program(self, program):
        if len(self.events) < self.count:
            e = next(self.prior)
            assert e["execution"] == len(self.events) + 1
            assert self.dsl.parse_node_to_str(program) == e["program"]
            self.events.append(
                {k: e[k] for k in ("execution", "program", "trace", "success")}
            )
            return sum(t[3] for t in e["trace"])
        # Every new draw goes through the same full-program evaluator from reset.
        result = super().evaluate_program(program)
        self.real_executions += 1
        return result


def extend(game, grammar, learner, method, seed, previous, cap, dest):
    name = f"{method}_{seed}"
    old_file = previous / "runs" / f"{name}.jsonl.gz"
    meta = json.loads((previous / "runs" / f"{name}.json").read_text())
    assert meta["variant"] == method and meta["seed"] == seed and meta["cap"] < cap
    output = dest / "runs"
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / f"{name}.json"
    if summary_path.exists() and "new_real_executions" in json.loads(
        summary_path.read_text()
    ):
        return
    if meta["first"] is not None:
        # The experiment stops at the first success at every budget.
        copyfile(old_file, output / old_file.name)
        row = dict(
            meta,
            cap=cap,
            new_real_executions=0,
            previously_executed=meta["executions"],
            seconds=0.0,
        )
    else:
        count = meta["executions"]
        assert count == meta["cap"]
        task = ContinuingTask(game, grammar.dsl, old_file, count)
        experiment(game, grammar, learner, method, seed, output, cap=cap, task=task)
        assert next(task.prior, None) is None
        for old, new in zip(read(old_file), task.events[:count], strict=True):
            assert new == old, (method, seed, new["execution"])
        row = json.loads(summary_path.read_text())
        assert task.real_executions == row["executions"] - count
        row.update(new_real_executions=task.real_executions, previously_executed=count)
    tmp = summary_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row) + "\n")
    tmp.replace(summary_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    game = load_game(args.source)
    with release(args.upstream):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        grammar = Grammar(make_dsl(), CONFIG)
        previous = ORIGINAL
        for cap in BUDGETS:
            dest = DEST / str(cap)
            for seed in args.seeds:
                for i in range(len(METHODS)):
                    method = list(METHODS)[(seed + i) % len(METHODS)]
                    extend(game, grammar, learner, method, seed, previous, cap, dest)
            previous = dest


if __name__ == "__main__":
    main()
