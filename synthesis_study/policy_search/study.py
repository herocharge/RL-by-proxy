"""Run independent, wall-time-limited seeds with the native four-start Karel evaluator."""

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import torch

from synthesis_study.common import OUT, PROTOCOL
from synthesis_study.upstream import release

CONFIG = json.loads(Path(__file__).with_name("settings.json").read_text())
OUTPUT = OUT.parent / "karel_policy_gradients"


def run(
    grammar,
    tasks,
    method,
    seed,
    cfg,
    learner,
    *,
    success_return=1.0,
    training_score=None,
):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    policy = learner.ActorCritic(len(grammar.templates), cfg)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg["learning_rate"])
    grammar.log_prior.cache_clear()
    baseline = 0.0
    best = float("-inf")
    events = []
    updates = batches = sampled = 0
    first = None
    start = time.perf_counter()
    deadline = start + cfg["seconds"]
    max_programs = (
        cfg["execution_cap"] // len(tasks) if "execution_cap" in cfg else float("inf")
    )
    while (
        time.perf_counter() < deadline and first is None and len(events) < max_programs
    ):
        batch = learner.sample(policy, grammar, cfg["batch_programs"], generator)
        sampled += len(batch.programs)
        rewards = []
        for program in batch.programs:
            if time.perf_counter() >= deadline or len(events) >= max_programs:
                break
            returns = [float(t.evaluate_program(program)) for t in tasks]
            reward = sum(returns) / len(tasks)
            # A training score may use the trace just produced. Official returns
            # still determine success, best return and execution accounting.
            score = (
                reward
                if training_score is None
                else sum(training_score(t) for t in tasks) / len(tasks)
            )
            rewards.append(score)
            best = max(best, reward)
            text = grammar.dsl.parse_node_to_str(program)
            execution = (len(events) + 1) * len(tasks)
            events.append(
                dict(
                    execution=execution,
                    program=text,
                    returns=returns,
                    updates=updates,
                    seconds=round(time.perf_counter() - start, 6),
                )
            )
            if training_score is not None:
                events[-1]["training_score"] = score
            if all(v == success_return for v in returns):
                first = execution
                break
        if (
            len(rewards) != len(batch.programs)
            or first is not None
            or len(events) >= max_programs
        ):
            break
        batches += 1
        if method == "grammar_prior":
            continue
        returns = torch.tensor(rewards)
        adv, target = learner.advantages(batch, returns, method, baseline, cfg)
        epochs = cfg["ppo_epochs"] if method == "ppo" else 1
        for _ in range(epochs):
            if time.perf_counter() >= deadline:
                break
            learner.update(policy, optimizer, batch, adv, target, method, cfg)
            updates += 1
        baseline = (
            cfg["reinforce_ema"] * baseline
            + (1 - cfg["reinforce_ema"]) * returns.mean().item()
        )
    elapsed = time.perf_counter() - start
    row = dict(
        method=method,
        seed=seed,
        real=len(events) * len(tasks),
        first=first,
        programs=len(events),
        sampled=sampled,
        repeat_programs=len(events) - len({e["program"] for e in events}),
        best_return=best,
        complete_batches=batches,
        updates=updates,
        wall_seconds=round(elapsed, 6),
    )
    return row, events


def save(rows, path):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--worker", type=int, required=True, choices=range(4))
    args = parser.parse_args()
    cfg = CONFIG
    torch.set_num_threads(1)
    assert (
        cfg["starts"] == PROTOCOL["karel"]["starts"]
        and cfg["seeds"] == PROTOCOL["karel"]["seeds"]
    )
    (OUTPUT / "runs").mkdir(parents=True, exist_ok=True)
    with release(args.upstream) as (_, _, configs):
        from prog_policies.karel import KarelDSL
        from prog_policies.karel_tasks import get_task_cls
        from .grammar import Grammar
        from . import learner

        task = next(c for c in configs if c["task_cls_name"] == cfg["task"])
        grammar = Grammar(KarelDSL(), cfg)
        # Initialize tensor kernels with dummy returns before any timed run.
        # This temporary network is discarded. It never interacts with Karel.
        torch.manual_seed(571)
        warm = learner.ActorCritic(len(grammar.templates), cfg)
        batch = learner.sample(
            warm, grammar, cfg["batch_programs"], torch.Generator().manual_seed(571)
        )
        adv, target = learner.advantages(
            batch, torch.zeros(cfg["batch_programs"]), "ppo", 0.0, cfg
        )
        learner.update(
            warm, torch.optim.Adam(warm.parameters()), batch, adv, target, "ppo", cfg
        )
        rows = []
        for seed in cfg["seeds"]:
            method = cfg["methods"][(seed + args.worker) % 4]
            tasks = [
                get_task_cls(cfg["task"])(task["env_args"], s) for s in cfg["starts"]
            ]
            row, events = run(grammar, tasks, method, seed, cfg, learner)
            path = OUTPUT / "runs" / f"{method}_{seed}.jsonl.gz"
            with gzip.open(path, "wt") as f:
                for e in events:
                    f.write(json.dumps(e, separators=(",", ":")) + "\n")
            rows.append(row)
            save(rows, OUTPUT / f"worker_{args.worker}.csv")
            print(method, seed, row["first"], row["real"], row["updates"], flush=True)


if __name__ == "__main__":
    main()
