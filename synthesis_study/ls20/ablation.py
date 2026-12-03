"""Predefined LS20 comparisons with one fixed start and identical execution caps."""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import load_game, make_dsl
from .exploration import Settings, run
from .scale import DEST as PREVIOUS, ScreenRecorder
from .trace_diagnosis import landmarks


DEST = PREVIOUS.parent / "ls20_ablation"
CAP = 2048
VARIANTS = {
    "learned_length": ("learned_length", Settings()),
    "shuffled_credit": ("shuffled_credit", Settings()),
    "history4": ("learned_disagreement", Settings(history_length=4)),
    "ensemble10": ("learned_disagreement", Settings(ensemble_size=10)),
    "hidden64": ("learned_disagreement", Settings(hidden=64)),
    "four_completions": ("learned_disagreement", Settings(completions=4)),
    "four_same_cost": ("learned_disagreement", Settings(families=4, completions=4)),
    "one_member_path": ("learned_disagreement", Settings(member_rollouts=1)),
    "five_member_paths": ("learned_disagreement", Settings(member_rollouts=5)),
    "length_credit": ("length_credit", Settings()),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS)
    )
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
            for i in range(len(args.variants)):
                name = args.variants[(seed + i) % len(args.variants)]
                method, settings = VARIANTS[name]
                recorder = ScreenRecorder(game)
                events, row = run(
                    recorder, grammar, learner, method, seed, CAP, 25, settings
                )
                row.update(variant=name, settings=asdict(settings))
                path = out / f"{name}_{seed}.jsonl.gz"
                with gzip.open(path.with_suffix(".tmp"), "wt") as file:
                    for event, locations in zip(events, recorder.paths, strict=True):
                        assert len(locations) == len(event["trace"]) + 1
                        event.update(landmarks(locations))
                        file.write(json.dumps(event, separators=(",", ":")) + "\n")
                path.with_suffix(".tmp").replace(path)
                path.with_suffix("").with_suffix(".json").write_text(
                    json.dumps(row) + "\n"
                )
                print(name, seed, row["first"], row["executions"], flush=True)


if __name__ == "__main__":
    main()
