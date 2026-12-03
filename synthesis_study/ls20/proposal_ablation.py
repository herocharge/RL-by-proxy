"""Paired cold-start LS20 searches with different proposal and replay settings."""

import argparse
import gzip
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import random

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import Task, load_game, make_dsl
from .exploration import Settings, run
from .exploration_model import Ensemble
from .neural_dynamics import NeuralEnsemble
from .level_two import DEST as ORIGINAL


DEST = ORIGINAL.parent / "ls20_proposal_ablation"
BASE = Settings(history_length=4)
VARIANTS = {
    "control": BASE,
    "gru64": replace(BASE, hidden=64),
    "gru128": replace(BASE, hidden=128),
    "trace_replay": BASE,
    "pool32": replace(BASE, families=16),
    "rewarded_programs": BASE,
    "neural_model": BASE,
}
NEURAL_REPLAY_WINDOWS = {"neural_full_replay": None, "neural_recent_replay": 128}
RUN_SETTINGS = {**VARIANTS, **dict.fromkeys(NEURAL_REPLAY_WINDOWS, BASE)}


class RewardedPrograms:
    """Likelihood training on complete, previously deployed, positive-return programs."""

    def __init__(self, seed):
        self.examples = {}
        self.rng = random.Random(seed + 44201)
        self.updates = self.draws = 0

    def observe(self, text, reward, batch, index):
        if reward <= 0 or text in self.examples:
            return
        if len(self.examples) == 16:
            oldest_lowest = min(self.examples, key=lambda k: self.examples[k][0])
            if reward < self.examples[oldest_lowest][0]:
                return
            del self.examples[oldest_lowest]
        n = int(batch.active[index].sum())
        self.examples[text] = (
            reward,
            batch.choices[index, :n].clone(),
            batch.priors[index, :n].clone(),
        )

    def loss(self, actor):
        if not self.examples:
            return None
        samples = self.rng.sample(
            list(self.examples.values()), min(4, len(self.examples))
        )
        losses = []
        for _, choices, priors in samples:
            previous = torch.cat((choices.new_tensor([actor.bos]), choices[:-1]))
            logits, _, _ = actor(previous.unsqueeze(0))
            logp = (logits[0] + priors).log_softmax(dim=-1)
            losses.append(-logp.gather(1, choices[:, None]).mean())
        self.updates += 1
        self.draws += len(samples)
        return 0.1 * torch.stack(losses).mean()


def one_seed(job):
    args, seed = job
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    game = load_game(args.source)
    with release(args.upstream):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        grammar = Grammar(make_dsl(), CONFIG)
        names = args.variants
        for j in range(len(names)):
            name = names[(seed + j) % len(names)]
            path = args.out / "runs" / f"{name}_{seed}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                assert (
                    saved["cap"],
                    saved["horizon"],
                    saved["wall_cap"],
                    saved["settings"],
                    saved["variant"],
                ) == (
                    args.cap,
                    args.horizon,
                    args.seconds,
                    asdict(RUN_SETTINGS[name]),
                    name,
                )
                if name in NEURAL_REPLAY_WINDOWS:
                    assert saved.get("replay_window") == NEURAL_REPLAY_WINDOWS[name]
                assert path.with_suffix(".jsonl.gz").exists()
                continue
            task = Task(game, grammar.dsl, target_level=2, action_limit=None)
            events, row = run(
                game,
                grammar,
                learner,
                "learned_disagreement",
                seed,
                args.cap,
                args.horizon,
                RUN_SETTINGS[name],
                target_level=2,
                task=task,
                wall_seconds=args.seconds,
                trace_replay=name == "trace_replay" or name in NEURAL_REPLAY_WINDOWS,
                replay_window=NEURAL_REPLAY_WINDOWS.get(name),
                model_factory=NeuralEnsemble
                if name == "neural_model" or name in NEURAL_REPLAY_WINDOWS
                else Ensemble,
                program_memory=RewardedPrograms(seed)
                if name == "rewarded_programs"
                else None,
            )
            row.update(
                variant=name,
                settings=asdict(RUN_SETTINGS[name]),
                wall_cap=args.seconds,
                real_action_limit=None,
                stop_reasons=dict(Counter(e["stop_reason"] for e in events)),
                level2_entries=sum(any(t[3] for t in e["trace"]) for e in events),
            )
            temp = path.with_suffix(".tmp")
            with gzip.open(temp, "wt") as f:
                for event in events:
                    f.write(json.dumps(event, separators=(",", ":")) + "\n")
            temp.replace(path.with_suffix(".jsonl.gz"))
            temp.write_text(json.dumps(row, indent=2) + "\n")
            temp.replace(path)
            print(
                f"{name} seed {seed}: {row['executions']} executions, {row['level2_entries']} entries, first clear {row['first']}, {row['seconds']:.1f}s",
                flush=True,
            )
            del events, task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument(
        "--variants", nargs="+", choices=RUN_SETTINGS, default=list(VARIANTS)
    )
    parser.add_argument("--cap", type=int, default=4096)
    parser.add_argument(
        "--horizon", type=int, default=25, help="Maximum imagined actions per candidate"
    )
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if min(args.cap, args.seconds, args.workers, args.horizon) < 1 or len(
        set(args.seeds)
    ) != len(args.seeds):
        parser.error("Positive budgets and distinct seeds are required.")
    (args.out / "runs").mkdir(parents=True, exist_ok=True)
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"
    jobs = [(args, seed) for seed in args.seeds]
    if len(jobs) == 1:
        one_seed(jobs[0])
        return
    # One process per seed, with independent model and constructor initialization for every arm.
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        list(pool.map(one_seed, jobs))


if __name__ == "__main__":
    main()
