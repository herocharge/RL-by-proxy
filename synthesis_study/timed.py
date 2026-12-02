"""Ten-second, execution-uncapped extension of the paired synthesis comparison."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import time

from .common import OUT, PROTOCOL
from .karel import EndRun, one
from .upstream import release

OUTPUT = OUT.parent / "synthesis_timed"
SECONDS = 10.0


class KarelTimer:
    """Interrupt proposal generation at the deadline. Finish any admitted four-start panel."""

    def start(self, now):
        self.deadline = now + SECONDS
        self.previous = signal.signal(signal.SIGALRM, self.expire)
        self.wait_for_candidate()

    @staticmethod
    def expire(*_):
        raise EndRun()

    def wait_for_candidate(self):
        left = self.deadline - time.perf_counter()
        if left <= 0:
            raise EndRun()
        signal.setitimer(signal.ITIMER_REAL, left)

    def begin_candidate(self):
        signal.setitimer(signal.ITIMER_REAL, 0)
        if time.perf_counter() >= self.deadline:
            raise EndRun()

    def close(self):
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, self.previous)


class Progress:
    def __init__(self):
        self.prefix = hashlib.sha256()
        self.prefix_executions = 0
        self.best = float("-inf")
        self.improvements = []

    def observe(self, execution, program, reward):
        if execution <= PROTOCOL["cap"]:
            self.prefix.update(program.encode() + b"\n")
            self.prefix_executions = execution
        if reward > self.best:
            self.best = reward
            self.improvements.append([execution, reward])

    def finish(self, row):
        assert self.best == row["best_return"]
        return dict(
            **row,
            prefix_executions=self.prefix_executions,
            prefix_sha256=self.prefix.hexdigest(),
            improvements=json.dumps(self.improvements),
        )


def save(rows, group):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / (group + ".csv")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def karel_group(args):
    cfg = PROTOCOL["karel"]
    rows = []
    with (
        release(args.upstream) as (native, ranked, configs),
        TemporaryDirectory() as tmp,
    ):
        params = next(p for p in configs if p["task_cls_name"] == args.group)
        for seed in cfg["seeds"]:
            # Rotate the method order by seed.
            methods = cfg["methods"]
            for i in range(len(methods)):
                method = methods[(seed + i) % len(methods)]
                progress = Progress()

                def record(e):
                    progress.observe(e["execution"], e["program"], e["mean_return"])

                row, _ = one(
                    native if method == "published_hc" else ranked,
                    params,
                    cfg,
                    method,
                    seed,
                    tmp,
                    timer=KarelTimer(),
                    record=record,
                )
                rows.append(progress.finish(row))
                save(rows, args.group)
            print(
                args.group,
                seed,
                [(r["method"], r["first"], r["real"]) for r in rows[-3:]],
                flush=True,
            )


def sokoban_group(args):
    from sokoban_proxy.game import Board
    from sokoban_proxy.study import Run
    from sokoban_proxy.models import model_search
    from .lgp import search

    rows = []
    cfg = PROTOCOL["sokoban"]
    thinking_seconds = json.loads(
        (OUT.parent / "sokoban_proxy/settings.json").read_text()
    )["think_seconds"]

    class TimedRun(Run):
        def execute(self, program):
            if time.perf_counter() >= self.deadline:
                raise EndRun()
            trace = super().execute(program)
            # Archive a prefix fingerprint and every improvement, without retaining all traces.
            progress.observe(
                self.calls,
                bytes(program).hex() if self.calls <= PROTOCOL["cap"] else "",
                trace.reward,
            )
            return trace

    for name in cfg["boards"]:
        board = Board(name, args.source)
        for seed in cfg["seeds"]:
            methods = ["linear_gp", "model_beam"]
            for method in methods[:: 1 if seed % 2 == 0 else -1]:
                progress = Progress()
                run = TimedRun(board, float("inf"))
                start = time.perf_counter()
                run.deadline = start + SECONDS
                try:
                    if method == "linear_gp":
                        search(run, seed, lambda *_: None)
                    else:
                        model_search(method, seed, run, thinking_seconds)
                except EndRun:
                    pass
                row = dict(
                    task=name,
                    method=method,
                    seed=seed,
                    first=run.first,
                    real=run.calls,
                    programs=run.calls,
                    best_return=run.best,
                    steps=run.steps,
                    peak_boxes=run.peak,
                    imagined=run.imagined,
                    model_steps=run.model_steps,
                    thinking_seconds=round(run.thinking, 6),
                    wall_seconds=round(time.perf_counter() - start, 6),
                    board_hash=board.hash,
                )
                rows.append(progress.finish(row))
                save(rows, args.group)
            print(
                name,
                seed,
                [(r["method"], r["first"], r["real"]) for r in rows[-2:]],
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group", choices=["sokoban", "StairClimberSparse", "MazeSparse", "TopOff"]
    )
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.group == "sokoban":
        if not args.source:
            parser.error("sokoban requires --source")
        sokoban_group(args)
    else:
        if not args.upstream:
            parser.error("Karel requires --upstream")
        karel_group(args)


if __name__ == "__main__":
    main()
