"""Run all baselines before the model phase. All counts are per independent run."""

import argparse
import csv
import json
from pathlib import Path
import time

from .baselines import BASELINES, direct
from .game import Board, NAMES, LIMIT


class Run:
    def __init__(self, board, cap):
        self.board, self.cap = board, cap
        self.calls = self.steps = self.cache_hits = self.proposals = 0
        self.imagined = self.model_steps = self.peak = self.best_final = 0
        self.first = None
        self.best = -float("inf")
        self.thinking = 0.0
        self.predictions = self.correct = self.pushes = self.correct_pushes = 0
        self.unseen = self.unseen_correct = 0
        self.rank_pairs = self.rank_correct = self.rank_ties = 0
        self.unknown = 0

    @property
    def available(self):
        return self.first is None and self.calls < self.cap

    def execute(self, program):
        if not self.available:
            raise RuntimeError("execution budget exhausted")
        self.calls += 1
        result = self.board.evaluate(program)
        self.steps += len(result.actions)
        self.best = max(self.best, result.reward)
        self.peak = max(self.peak, result.peak)
        self.best_final = max(self.best_final, result.final)
        if result.success:
            self.first = self.calls
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["baselines", "models", "controls", "early"])
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("results/sokoban_proxy"))
    p.add_argument("--calls", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    p.add_argument("--boards", nargs="+", choices=NAMES, default=NAMES)
    p.add_argument("--think-seconds", type=float, default=4.0)
    args = p.parse_args()
    if args.calls <= 0 or args.think_seconds < 0:
        p.error("invalid budget")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {
        "boards": list(args.boards),
        "seeds": args.seeds,
        "calls": args.calls,
        "think_seconds": args.think_seconds,
        "horizon": LIMIT,
        "baseline_methods": BASELINES,
    }
    settings_path = args.output / "settings.json"
    encoded = json.dumps(settings, indent=2) + "\n"
    if settings_path.exists() and settings_path.read_text() != encoded:
        p.error("different settings in output directory")
    settings_path.write_text(encoded)
    if args.phase != "baselines":
        from .models import METHODS, model_search

        if not (args.output / "baselines.csv").exists():
            p.error("complete baseline phase first")
        methods = (
            METHODS
            if args.phase == "models"
            else ("gru_reinforce", "oracle_beam", "prefix_actor")
        )
        if args.phase == "early":
            methods = ("memory_beam", "model_beam")
    else:
        methods = BASELINES
    rows = []
    for name in args.boards:
        board = Board(name, args.source)
        for method in methods:
            group = []
            for seed in args.seeds:
                run = Run(
                    board, min(args.calls, 10) if args.phase == "early" else args.calls
                )
                start = time.perf_counter()
                if args.phase == "baselines":
                    direct(method, seed, run)
                elif method == "gru_reinforce":
                    from .controls import gru

                    gru(seed, run)
                elif args.phase == "early":
                    model_search(
                        method,
                        seed,
                        run,
                        args.think_seconds,
                        warmup=2,
                        diagnostic_pairs=0,
                    )
                else:
                    model_search(method, seed, run, args.think_seconds)
                elapsed = time.perf_counter() - start
                row = dict(
                    board=name,
                    board_hash=board.hash,
                    method=method,
                    seed=seed,
                    first=run.first,
                    real=run.calls,
                    steps=run.steps,
                    proposals=run.proposals,
                    cache_hits=run.cache_hits,
                    imagined=run.imagined,
                    model_steps=run.model_steps,
                    thinking=round(run.thinking, 4),
                    best_return=run.best,
                    peak_boxes=run.peak,
                    best_final_boxes=run.best_final,
                    prediction_checks=run.predictions,
                    correct=run.correct,
                    pushes=run.pushes,
                    correct_pushes=run.correct_pushes,
                    novel_checks=run.unseen,
                    novel_correct=run.unseen_correct,
                    unknown=run.unknown,
                    rank_pairs=run.rank_pairs,
                    rank_correct=run.rank_correct,
                    rank_ties=run.rank_ties,
                    wall_seconds=round(elapsed, 4),
                )
                rows.append(row)
                group.append(row)
            print(
                name,
                method,
                "first:",
                [r["first"] for r in group],
                "peak:",
                [r["peak_boxes"] for r in group],
                flush=True,
            )
    path = args.output / (args.phase + ".csv")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


if __name__ == "__main__":
    main()
