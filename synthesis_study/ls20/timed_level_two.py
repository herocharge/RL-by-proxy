"""Run one cold-start LS20 search with wall time as its only search budget."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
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


class TraceWriter:
    """Append complete gzip members so intermediate traces can be read during search."""

    def __init__(self, archive, entries):
        self.archive = archive
        self.entries = entries
        self.rows = csv.writer(entries)
        self.rows.writerow(
            (
                "execution",
                "seconds",
                "level1_clear_action",
                "level2_actions",
                "stop_reason",
                "level2_clear",
            )
        )
        self.entries.flush()
        self.pending = bytearray()
        self.best = -1

    def write(self, event):
        self.pending.extend((json.dumps(event, separators=(",", ":")) + "\n").encode())
        first = next((i for i, t in enumerate(event["trace"], 1) if t[3]), None)
        if first is not None:
            moves = len(event["trace"]) - first
            self.rows.writerow(
                (
                    event["execution"],
                    round(event["elapsed_seconds"], 3),
                    first,
                    moves,
                    event["stop_reason"],
                    int(event["success"]),
                )
            )
            self.entries.flush()
            if moves > self.best or event["success"]:
                self.best = max(self.best, moves)
                print(
                    f"Execution {event['execution']}: {moves} level-2 actions, {event['stop_reason']}",
                    flush=True,
                )
        if event["execution"] % 64 == 0 or first is not None:
            self.flush()

    def flush(self):
        if self.pending:
            self.archive.write(gzip.compress(self.pending, compresslevel=3, mtime=0))
            self.archive.flush()
            self.pending.clear()


class ReportingTask(Task):
    def __init__(self, game, dsl, writer=None):
        super().__init__(game, dsl, target_level=2, action_limit=None)
        self.entries = 0
        self.longest = 0
        self.writer = writer

    def archive_previous(self):
        # By the next deployment the learner has added its forecasts and consumed
        # the real trace. This timed method has no historical trace replay.
        if self.writer and self.events and "trace" in self.events[-1]:
            e = self.events[-1]
            self.writer.write(e)
            self.events[-1] = {"stop_reason": e["stop_reason"], "success": e["success"]}

    def evaluate_program(self, program):
        self.archive_previous()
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
    parser.add_argument(
        "--cyclic-grammar",
        action="store_true",
        help="Use the cyclic subset of the original DSL",
    )
    parser.add_argument(
        "--stream-traces",
        action="store_true",
        help="Write completed traces and a level-2 entry table during search",
    )
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("Time budget must be positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    game = load_game(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    prefix = "cyclic_disagreement4" if args.cyclic_grammar else "disagreement4"
    dest = args.out / f"{prefix}_{args.seed}_{args.seconds}s"
    with ExitStack() as stack:
        stack.enter_context(release(args.upstream))
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        dsl = make_dsl()
        grammar_class = Grammar
        if args.cyclic_grammar:
            from .cold_start_grammar import CyclicGrammar

            grammar_class = CyclicGrammar
        writer = None
        if args.stream_traces:
            archive = stack.enter_context(dest.with_suffix(".jsonl.gz").open("xb"))
            entries = stack.enter_context(
                (args.out / "level2_entries.csv").open("x", newline="")
            )
            writer = TraceWriter(archive, entries)
        task = ReportingTask(game, dsl, writer)
        method, settings = METHODS["disagreement4"]
        events, row = run(
            game,
            grammar_class(dsl, CONFIG),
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
        if writer:
            task.archive_previous()
            writer.flush()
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
    if args.cyclic_grammar:
        row["grammar"] = "cyclic"
    tmp = dest.with_suffix(".tmp")
    if not args.stream_traces:
        with gzip.open(tmp, "wt") as file:
            for e in events:
                file.write(json.dumps(e, separators=(",", ":")) + "\n")
        tmp.replace(dest.with_suffix(".jsonl.gz"))
    tmp.write_text(json.dumps(row, indent=2) + "\n")
    tmp.replace(dest.with_suffix(".json"))
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
