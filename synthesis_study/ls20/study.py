"""Compare the seven fixed-maze constructors on LS20 level 1."""

import argparse
import gzip
import json
import time
from pathlib import Path

import torch

from ..common import OUT, PROTOCOL
from ..karel_model import Ranker
from ..policy_search.study import CONFIG, run
from ..upstream import release
from .environment import HORIZON, ImaginedScreen, Task, load_game, make_dsl


DEST = OUT.parent / "ls20_fixed_level"
METHODS = PROTOCOL["karel"]["methods"] + CONFIG["methods"]


def hill(cls, task, dsl, seed, cap):
    class Finished(Exception):
        pass

    class LimitedTask:
        def evaluate_program(self, program):
            reward = task.evaluate_program(program)
            if reward == 1 or len(task.events) >= cap:
                raise Finished
            return reward

    class Search(cls):
        # Replace the released Karel task/file setup only. Its initialization of
        # RNGs, proposals, mutations, neighbor acceptance and restarts is reused.
        def __init__(self):
            self.dsl = dsl
            self.task_envs = [LimitedTask()]
            self.search_seed = seed
            self.torch_device = torch.device("cpu")
            self.parse_method_args({"k": PROTOCOL["karel"]["neighbors"]})
            if task.ranker:
                self.rank = task.ranker.rank

        def log(self, message):
            pass

        def save_best(self):
            pass

    runner = Search()
    try:
        runner.init_search_state()
        while True:
            runner.search_iteration()
            runner.current_iteration += 1
    except Finished:
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=CONFIG["seeds"])
    parser.add_argument("--cap", type=int, default=512)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    if args.cap < 1:
        parser.error("--cap must be positive")
    torch.set_num_threads(1)
    game = load_game(args.source)
    cfg = dict(CONFIG, execution_cap=args.cap, seconds=float("inf"))
    model_cfg = dict(PROTOCOL["karel"], imagined_horizon=HORIZON)
    runs = args.out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    with release(args.upstream) as (native, ranked, _):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        dsl = make_dsl()
        grammar = Grammar(dsl, cfg)
        for seed in args.seeds:
            for index in range(len(METHODS)):
                method = METHODS[(index + seed) % len(METHODS)]
                start = time.perf_counter()
                ranker = None
                if method in ("model_complete", "model_partial"):
                    ranker = Ranker(model_cfg, seed, method, dsl, ImaginedScreen)
                task = Task(game, dsl, ranker)
                updates = None
                if method in CONFIG["methods"]:
                    row, events = run(grammar, [task], method, seed, cfg, learner)
                    assert row["real"] == len(task.events)
                    for e, sample in zip(task.events, events, strict=True):
                        assert e["program"] == sample["program"]
                        assert float(e["success"]) == sample["returns"][0]
                        e["updates"] = sample["updates"]
                    updates = row["updates"]
                else:
                    hill(ranked if ranker else native, task, dsl, seed, args.cap)
                elapsed = time.perf_counter() - start
                events = task.events
                first = next((e["execution"] for e in events if e["success"]), None)
                assert len(events) == (first or args.cap)
                metrics = dict(
                    method=method,
                    seed=seed,
                    cap=args.cap,
                    first=first,
                    executions=len(events),
                    actions=sum(len(e["trace"]) for e in events),
                    best_return=int(first is not None),
                    updates=updates,
                    imagined=ranker.rollouts if ranker else 0,
                    reordered_batches=ranker.reordered_batches if ranker else 0,
                    thinking_seconds=round(ranker.used, 6) if ranker else 0,
                    seconds=round(elapsed, 6),
                )
                path = runs / f"{method}_{seed}.jsonl.gz"
                with gzip.open(path.with_suffix(".tmp"), "wt") as file:
                    for e in events:
                        file.write(json.dumps(e, separators=(",", ":")) + "\n")
                path.with_suffix(".tmp").replace(path)
                path.with_suffix("").with_suffix(".json").write_text(
                    json.dumps(metrics) + "\n"
                )
                print(
                    f"{method} seed={seed} executions={len(events)} first={first}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
