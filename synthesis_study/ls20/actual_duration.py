"""Run direct REINFORCE on real trace duration in the fixed LS20 level-1 experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from itertools import islice
from pathlib import Path

import torch

from ..policy_search.study import CONFIG, run, save
from ..upstream import release
from .ablation import CAP, DEST as COMPARISON
from .environment import HORIZON, Task, load_game, make_dsl
from .level_two_summary import read

DEST = COMPARISON.parent / "ls20_actual_duration"
TRAINING_HORIZON = 25
SEEDS = tuple(range(10))


def actual_duration(task):
    actions = len(task.events[-1]["trace"])
    return min(actions, TRAINING_HORIZON) / TRAINING_HORIZON


def run_seed(job):
    seed, source, upstream, out = job
    stem = out / "runs" / f"actual_duration_{seed}"
    meta = stem.with_suffix(".json")
    if meta.exists() and stem.with_suffix(".jsonl.gz").exists():
        return
    torch.set_num_threads(1)
    cfg = dict(CONFIG, execution_cap=CAP, seconds=float("inf"))
    game = load_game(source)
    with release(upstream):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        dsl = make_dsl()
        task = Task(game, dsl, target_level=1, action_limit=HORIZON)
        row, draws = run(
            Grammar(dsl, cfg),
            [task],
            "reinforce",
            seed,
            cfg,
            learner,
            training_score=actual_duration,
        )
    assert row["real"] == len(task.events) == (row["first"] or CAP)
    tmp = stem.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as stream:
        for event, draw in zip(task.events, draws, strict=True):
            assert (event["execution"], event["program"], float(event["success"])) == (
                draw["execution"],
                draw["program"],
                draw["returns"][0],
            )
            event.update(training_score=draw["training_score"], updates=draw["updates"])
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")
    tmp.replace(stem.with_suffix(".jsonl.gz"))
    row.update(
        method="actual_duration",
        cap=CAP,
        training_horizon=TRAINING_HORIZON,
        real_action_limit=HORIZON,
        actions=sum(len(e["trace"]) for e in task.events),
    )
    tmp.write_text(json.dumps(row, indent=2) + "\n")
    tmp.replace(meta)
    print(
        f"Seed {seed}: first clear {row['first']}, {row['real']} executions", flush=True
    )


def summarize(out):
    paired = []
    for seed in SEEDS:
        stem = out / "runs" / f"actual_duration_{seed}"
        row = json.loads(stem.with_suffix(".json").read_text())
        assert (
            row["seed"],
            row["cap"],
            row["training_horizon"],
            row["real_action_limit"],
        ) == (seed, CAP, TRAINING_HORIZON, HORIZON)
        original = COMPARISON / "baselines" / "runs" / f"reinforce_{seed}.jsonl.gz"
        opening = list(islice(read(original), CONFIG["batch_programs"]))
        assert len(opening) == CONFIG["batch_programs"]
        successes, actions = [], 0
        for i, e in enumerate(read(stem.with_suffix(".jsonl.gz")), 1):
            trace = e["trace"]
            assert e["execution"] == i and len(trace) <= HORIZON
            assert (
                e["training_score"]
                == min(len(trace), TRAINING_HORIZON) / TRAINING_HORIZON
            )
            assert e["success"] == bool(sum(step[3] for step in trace))
            assert e["updates"] == (i - 1) // CONFIG["batch_programs"]
            if i <= len(opening):
                assert all(
                    e[k] == opening[i - 1][k] for k in ("program", "trace", "success")
                )
            if e["success"]:
                assert trace[-1][3:] == [1.0, True]
                successes.append(i)
            actions += len(trace)
        assert actions == row["actions"] and i == row["real"] == (row["first"] or CAP)
        assert successes == ([row["first"]] if row["first"] else [])
        world = COMPARISON / "runs" / f"learned_length_{seed}"
        model = json.loads(world.with_suffix(".json").read_text())
        assert (model["seed"], model["method"], model["cap"], model["horizon"]) == (
            seed,
            "learned_length",
            CAP,
            TRAINING_HORIZON,
        )
        model_successes = [
            e["execution"] for e in read(world.with_suffix(".jsonl.gz")) if e["success"]
        ]
        assert (
            model_successes == [model["first"]]
            and model["executions"] == model["first"]
        )
        paired.append(
            dict(
                seed=seed,
                actual_first=row["first"],
                model_first=model["first"],
                actual_executions=row["real"],
                model_executions=model["executions"],
                actual_actions=actions,
                model_actions=model["actions"],
                actual_seconds=row["wall_seconds"],
                model_seconds=model["seconds"],
            )
        )
    save(paired, out / "per_seed.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--out", default=DEST, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    (args.out / "runs").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(
            pool.map(
                run_seed, [(s, args.source, args.upstream, args.out) for s in SEEDS]
            )
        )
    summarize(args.out)


if __name__ == "__main__":
    main()
