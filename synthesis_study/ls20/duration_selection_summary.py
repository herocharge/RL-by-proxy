"""Audit random deployment with imagined-duration training and compare first clears."""

import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import random

from ..policy_search.study import save
from .ablation import CAP, DEST as RANKED
from .actual_duration import DEST as DIRECT, SEEDS, TRAINING_HORIZON
from .environment import HORIZON
from .exploration import DEPLOYMENTS_PER_BATCH, RANDOM_DURATION_METHOD, WARMUP, choose
from .level_two_summary import read

OUT = RANKED.parent / "ls20_duration_random_selection"
POOL_SIZE = 16


def audit(seed, out):
    stem = out / "runs" / f"{RANDOM_DURATION_METHOD}_{seed}"
    stats = json.loads(stem.with_suffix(".json").read_text())
    assert (stats["method"], stats["seed"], stats["cap"], stats["horizon"]) == (
        RANDOM_DURATION_METHOD,
        seed,
        CAP,
        TRAINING_HORIZON,
    )
    ranked_events = RANKED / "runs" / f"learned_length_{seed}.jsonl.gz"
    warmup = list(islice(read(ranked_events), WARMUP))
    assert len(warmup) == WARMUP
    uniform_rng = random.Random(seed + 101)
    ranked_rng = random.Random(seed + 101)
    first = None
    actions = imagined_steps = different = 0
    for i, e in enumerate(read(stem.with_suffix(".jsonl.gz")), 1):
        assert e["execution"] == i and first is None
        lens = e["imagined_lengths"]
        assert len(lens) == POOL_SIZE and all(0 <= k <= TRAINING_HORIZON for k in lens)
        imagined_steps += sum(lens)
        # With flat scores, the search's two-stage tie breaking selects the
        # first slot in a uniform permutation. Check it independent of choose().
        assert e["choice"] == uniform_rng.sample(range(POOL_SIZE), POOL_SIZE)[0]
        ranked_slot = choose(lens if i > WARMUP else [0] * POOL_SIZE, ranked_rng)
        different += ranked_slot != e["choice"]
        assert e["updates"] == max(0, (i - 1 - WARMUP) // DEPLOYMENTS_PER_BATCH)
        if i <= WARMUP:
            assert all(
                e[k] == warmup[i - 1][k]
                for k in (
                    "program",
                    "trace",
                    "imagined_lengths",
                    "imagined_scores",
                    "choice",
                    "success",
                )
            )
        trace = e["trace"]
        actions += len(trace)
        assert len(trace) <= HORIZON and e["success"] == (sum(t[3] for t in trace) == 1)
        if e["success"]:
            assert trace[-1][3:] == [1.0, True]
            first = i
    assert i == stats["executions"] == (first or CAP) and first == stats["first"]
    assert (actions, i * POOL_SIZE, imagined_steps) == (
        stats["actions"],
        stats["imagined"],
        stats["imagined_steps"],
    )
    return dict(
        random_first=first,
        random_executions=i,
        random_actions=actions,
        random_seconds=stats["seconds"],
        random_imagined=stats["imagined"],
        random_imagined_actions=imagined_steps,
        choices_different_from_ranking=different,
    )


def summarize(out):
    with (DIRECT / "per_seed.csv").open() as f:
        reference = list(csv.DictReader(f))
    assert [int(r["seed"]) for r in reference] == list(SEEDS)
    rows = []
    for seed, ref in zip(SEEDS, reference, strict=True):
        rows.append(
            dict(
                seed=seed,
                **audit(seed, out),
                direct_first=ref["actual_first"],
                direct_executions=int(ref["actual_executions"]),
                direct_actions=int(ref["actual_actions"]),
                ranked_first=ref["model_first"],
                ranked_executions=int(ref["model_executions"]),
                ranked_actions=int(ref["model_actions"]),
            )
        )
    save(rows, out / "per_seed.csv")
    totals = []
    for arm in ("direct", "random", "ranked"):
        firsts = sorted(int(r[f"{arm}_first"]) for r in rows if r[f"{arm}_first"])
        total = sum(r[f"{arm}_executions"] for r in rows)
        totals.append(
            dict(
                method=arm,
                executions=total,
                mean_spent=total / len(rows),
                real_actions=sum(r[f"{arm}_actions"] for r in rows),
                executions_to_five_clears=firsts[4] if len(firsts) >= 5 else None,
                **{
                    f"solves_by_{n}": sum(i <= n for i in firsts)
                    for n in (500, 1000, 1500, CAP)
                },
            )
        )
    save(totals, out / "comparison.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    summarize(p.parse_args().out)
