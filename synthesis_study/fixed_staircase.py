"""Run the seven search methods on one frozen Karel instance."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import dataclass

import torch

from .common import PROTOCOL
from .karel import one
from .policy_search.study import CONFIG, OUTPUT, run
from .timed import KarelTimer, SECONDS
from .upstream import release


DEST = OUTPUT.parent / "karel_single_staircase"
TASK_SEED = 1
BOARD_HASH = "6326442ca6c9b1b61ecbc166864eb98b949561e1ad02b050072618975877309d"
METHODS = [*PROTOCOL["karel"]["methods"], *CONFIG["methods"]]


@dataclass(frozen=True)
class FixedBoard:
    task: str
    seed: int
    start: tuple
    marker: tuple
    sha256: str
    destination: Path
    title: str


BOARDS = {
    "stairs": FixedBoard(
        CONFIG["task"],
        TASK_SEED,
        (5, 6, 1),
        (1, 10),
        BOARD_HASH,
        DEST,
        "One fixed Karel staircase · four rises",
    ),
    "maze": FixedBoard(
        "MazeSparse",
        0,
        (10, 1, 1),
        (7, 9),
        "8160fe75842a1970a7380d91edce29082da2289b2f6015ab28131aa2d97f924a",
        OUTPUT.parent / "karel_single_maze",
        "One fixed Karel maze · six junctions on the route",
    ),
}


def fixed_task(task_class, params, board=BOARDS["stairs"]):
    class AuditedTask(task_class):
        executions = 0

        def reset_environment(self):
            super().reset_environment()
            state = self.environment.get_state()
            assert hashlib.sha256(state.tobytes()).hexdigest() == board.sha256
            assert tuple(self.environment.get_hero_pos()) == board.start
            assert tuple(self.marker_position) == board.marker

        def evaluate_program(self, program):
            self.executions += 1
            return super().evaluate_program(program)

    return AuditedTask(params["env_args"], board.seed)


def save_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--board", choices=BOARDS, default="stairs")
    args = parser.parse_args()
    board = BOARDS[args.board]
    dest = board.destination
    torch.set_num_threads(1)
    cfg = dict(CONFIG, task=board.task, starts=[board.seed])
    search = dict(PROTOCOL["karel"], starts=[board.seed])
    assert cfg["seconds"] == SECONDS
    runs = dest / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    with (
        release(args.upstream) as (native, ranked, configs),
        TemporaryDirectory() as tmp,
    ):
        from prog_policies.karel import KarelDSL
        from prog_policies.karel_tasks import get_task_cls
        from .policy_search import learner
        from .policy_search.grammar import Grammar

        params = next(c for c in configs if c["task_cls_name"] == board.task)
        cls = get_task_cls(cfg["task"])
        grammar = Grammar(KarelDSL(), cfg)
        settings = dict(
            task=cfg["task"],
            task_seed=board.seed,
            env_args=params["env_args"],
            start_row_column=board.start[:2],
            facing=("north", "east", "south", "west")[board.start[2]],
            marker_row_column=board.marker,
            board_sha256=board.sha256,
            source_revision=search["revision"],
            policy_gradient=cfg,
            hill=search,
            methods=METHODS,
            stopping_seconds=SECONDS,
        )
        (dest / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        rows = []
        for seed in cfg["seeds"]:
            for i in range(len(METHODS)):
                method = METHODS[(i + seed) % len(METHODS)]
                task = fixed_task(cls, params, board)
                if method in cfg["methods"]:
                    row, events = run(grammar, [task], method, seed, cfg, learner)
                else:
                    row, events = one(
                        native if method == "published_hc" else ranked,
                        params,
                        search,
                        method,
                        seed,
                        tmp,
                        timer=KarelTimer(),
                        task_envs=[task],
                    )
                assert task.executions == row["real"] == row["programs"] == len(events)
                assert all(e["execution"] == j for j, e in enumerate(events, 1))
                row.update(
                    task=cfg["task"], task_seed=board.seed, board_sha256=board.sha256
                )
                rows.append(row)
                path = runs / f"{method}_{seed}.jsonl.gz"
                with gzip.open(path.with_suffix(".tmp"), "wt") as handle:
                    for event in events:
                        handle.write(json.dumps(event, separators=(",", ":")) + "\n")
                path.with_suffix(".tmp").replace(path)
                save_rows(dest / "per_seed.csv", rows)
                print(
                    f"{method} seed {seed}: first={row['first']} executions={task.executions}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
