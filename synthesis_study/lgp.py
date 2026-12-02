"""A fixed-length, steady-state linear genetic programming baseline."""

import argparse
import random
import time

from sokoban_proxy.game import Board, LIMIT
from sokoban_proxy.baselines import random_program, mutate
from sokoban_proxy.study import Run
from .common import PROTOCOL, save_records


def search(run, seed, record):
    cfg = PROTOCOL["sokoban"]
    rng = random.Random(seed)
    population = []
    while run.available:
        if len(population) < cfg["population"]:
            p = random_program(rng)
            op = "initialize"
        else:

            def parent():
                return max(
                    rng.sample(population, cfg["tournament"]),
                    key=lambda x: x[0],
                )[1]

            p = parent()
            op = "copy"
            if rng.random() < cfg["crossover_probability"]:
                other = parent()
                length = rng.randint(1, cfg["max_segment"])
                a, b = (rng.randrange(LIMIT - length + 1) for _ in range(2))
                p = p[:a] + other[b : b + length] + p[a + length :]
                op = "cross"
            if rng.random() < cfg["mutation_probability"]:
                p = mutate(p, rng)
                op += "+mutate"
        result = run.execute(p)
        if len(population) < cfg["population"]:
            population.append((result.reward, p))
        else:
            # Replace the loser of a fresh tournament, including on ties.
            i = min(
                rng.sample(range(len(population)), cfg["tournament"]),
                key=lambda i: population[i][0],
            )
            population[i] = (result.reward, p)
        record(p, op, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    cfg = PROTOCOL["sokoban"]
    rows = []
    events = []
    for name in cfg["boards"]:
        board = Board(name, args.source)
        for seed in cfg["seeds"]:
            run = Run(board, PROTOCOL["cap"])

            def record(p, op, result):
                events.append(
                    dict(
                        board=name,
                        seed=seed,
                        execution=run.calls,
                        operator=op,
                        program=bytes(p).hex(),
                        reward=result.reward,
                        success=result.success,
                        steps=len(result.actions),
                        peak=result.peak,
                        final=result.final,
                    )
                )

            start = time.perf_counter()
            search(run, seed, record)
            rows.append(
                dict(
                    board=name,
                    board_hash=board.hash,
                    method="linear_gp",
                    seed=seed,
                    real=run.calls,
                    first=run.first,
                    best_return=run.best,
                    peak_boxes=run.peak,
                    best_final_boxes=run.best_final,
                    primitive_steps=run.steps,
                    wall_seconds=round(time.perf_counter() - start, 5),
                )
            )
        print(name, [r["first"] for r in rows if r["board"] == name], flush=True)
    save_records("sokoban_lgp", rows, events)


if __name__ == "__main__":
    main()
