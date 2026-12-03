"""Run the unchanged constructors with more executions and record public screen landmarks."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from arcengine import GameAction

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import load_game, make_dsl
from .exploration import DEST as ORIGINAL, METHODS, run


DEST = ORIGINAL.parent / "ls20_scale"
EXIT = (7, 2)


def location(frame, target):
    # Level 1 has a five-pixel grid. The avatar has an orange strip at its top.
    cells = np.flatnonzero(frame[:50:5, 1:56:5] == 12)
    if len(cells) != 1:
        return None
    y, x = divmod(int(cells[0]), 11)
    matches = np.array_equal(frame[55:61:2, 3:9:2], target)
    return [x, y, bool(matches)]


class ScreenRecorder:
    """Pass the game output through verbatim. Only the experiment logger sees paths."""

    def __init__(self, game):
        self.game = game
        self.paths = []

    def __call__(self):
        game = self.game()
        path = []
        self.paths.append(path)

        class Recorded:
            def perform_action(self, action, raw):
                result = game.perform_action(action, raw=raw)
                frame = result.frame[-1]
                if action.id == GameAction.RESET:
                    self.target = frame[11:14, 35:38].copy()
                    assert location(frame, self.target) == [7, 9, False]
                if result.levels_completed:
                    # The final displayed frame may already be from level 2.
                    path.append([*EXIT, True])
                else:
                    path.append(location(frame, self.target))
                return result

        return Recorded()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    game = load_game(args.source)
    out = DEST / "runs"
    out.mkdir(parents=True, exist_ok=True)
    with release(args.upstream):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        grammar = Grammar(make_dsl(), CONFIG)
        for seed in args.seeds:
            for i in range(len(METHODS)):
                method = METHODS[(seed + i) % len(METHODS)]
                observer = ScreenRecorder(game)
                events, summary = run(
                    observer, grammar, learner, method, seed, 2048, 25
                )
                name = f"{method}_{seed}.jsonl.gz"
                with gzip.open(ORIGINAL / "runs" / name, "rt") as file:
                    archived = [json.loads(line) for line in file]
                assert len(events) >= len(archived)
                for new, old in zip(events, archived):
                    assert json.loads(json.dumps(new)) == old, (
                        method,
                        seed,
                        new["execution"],
                    )
                path = out / name
                with gzip.open(path.with_suffix(".tmp"), "wt") as file:
                    for e, positions in zip(events, observer.paths, strict=True):
                        assert len(positions) == len(e["trace"]) + 1
                        e["locations"] = positions
                        file.write(json.dumps(e, separators=(",", ":")) + "\n")
                path.with_suffix(".tmp").replace(path)
                path.with_suffix("").with_suffix(".json").write_text(
                    json.dumps(summary) + "\n"
                )
                print(method, seed, summary["first"], summary["executions"], flush=True)


if __name__ == "__main__":
    main()
