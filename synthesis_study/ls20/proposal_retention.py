"""Test retention and generalization on held-out traces from identical control histories."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import torch

from .exploration_model import Ensemble
from .level_two_summary import read
from .neural_dynamics import NeuralEnsemble
from .proposal_ablation import DEST
from .trace_diagnosis import write_csv
from .world_model_curve import Errors, transitions


def held_out(program):
    # All occurrences of one complete program belong to the same partition.
    return hashlib.sha256(program.encode()).digest()[0] < 32


def error_rows(models, probe, seen, seed, checkpoint, name):
    keys = list(dict.fromkeys(k for k, outcome, level in probe))
    for method, model in models.items():
        if isinstance(model, NeuralEnsemble):
            outcomes = [
                r[0]
                for i in range(0, len(keys), 512)
                for r in model.outcomes(keys[i : i + 512])
            ]
        else:
            outcomes = [model.predict(*k)[0] for k in keys]
        predictions = dict(zip(keys, outcomes, strict=True))
        errors = defaultdict(Errors)
        for (key, outcome, level), count in probe.items():
            errors[level, key in seen].add(predictions[key], key[1], outcome, count)
        for (level, familiar), err in sorted(errors.items()):
            yield dict(
                seed=seed,
                checkpoint=checkpoint,
                probe=name,
                model=method,
                level=level,
                familiar=int(familiar),
                **vars(err),
            )


def one_seed(root, seed, recent_window=None):
    path = root / "runs" / f"control_{seed}.json"
    n = json.loads(path.read_text())["executions"]
    assert n >= 1024
    archive = path.with_suffix(".jsonl.gz")
    probes = {"first_512": Counter(), "last_512": Counter()}
    for event in read(archive):
        i = event["execution"]
        if held_out(event["program"]) and (i <= 512 or i > n - 512):
            probes["first_512" if i <= 512 else "last_512"].update(
                transitions(event["trace"], 4)
            )
    if recent_window is None:
        kinds = {
            "table": Ensemble,
            "table_replay": Ensemble,
            "neural": NeuralEnsemble,
            "neural_replay": NeuralEnsemble,
            "neural_extra_current": NeuralEnsemble,
        }
        extra_updates = ("table_replay", "neural_replay", "neural_extra_current")
    else:
        kinds = {"table_recent": Ensemble, "neural_recent": NeuralEnsemble}
        extra_updates = tuple(kinds)
    models = {name: kind(seed + 907, 5, 4) for name, kind in kinds.items()}
    draw = random.Random(seed + 43349)
    replays = {k: random.Random(seed + 43711) for k in extra_updates}
    seen = set()
    history = []
    rows = []
    for event in read(archive):
        trace = event["trace"]
        i = event["execution"]
        if not held_out(event["program"]):
            for m in models.values():
                m.learn(trace)
            seen.update(k for k, _, _ in transitions(trace, 4))
            if (len(history) + 1) % 8 == 0:
                start = max(0, len(history) - recent_window) if recent_window else 0
                old = history[draw.randrange(start, len(history))]
                for name, rng in replays.items():
                    models[name].learn(
                        trace if name == "neural_extra_current" else old, replay_rng=rng
                    )
            history.append(trace)
        if i in (512, 2048, n):
            for name, probe in probes.items():
                rows.extend(error_rows(models, probe, seen, seed, i, name))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEST)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    p.add_argument(
        "--recent-window",
        type=int,
        help="Replay only from this many preceding training traces",
    )
    a = p.parse_args()
    if a.recent_window is not None and a.recent_window < 1:
        p.error("--recent-window must be a positive number of traces")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = a.root / (
        f"retention_recent_{a.recent_window}" if a.recent_window else "retention"
    )
    out.mkdir(exist_ok=True)
    for seed in a.seeds:
        rows = one_seed(a.root, seed, a.recent_window)
        write_csv(out / f"seed_{seed}.csv", rows)
        print(f"Finished fixed-history diagnostics for seed {seed}", flush=True)


if __name__ == "__main__":
    main()
