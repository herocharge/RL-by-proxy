"""Measure real executions to the first level-2 clear in the online neural replay study."""

import argparse
from dataclasses import asdict
from itertools import islice
import json
from pathlib import Path

from ..report import wilson
from .level_two_summary import read
from .proposal_ablation import BASE, DEST as CONTROL, NEURAL_REPLAY_WINDOWS
from .proposal_summary import inspect, verify_winners
from .trace_diagnosis import write_csv


def check_prefix(left, right, length):
    # Deployment and model scoring precede replay in the same execution.
    fields = (
        "program",
        "trace",
        "choice",
        "imagined_scores",
        "imagined_rewards",
        "updates",
    )
    for i, (a, b) in enumerate(
        zip(islice(read(left), length), islice(read(right), length), strict=True), 1
    ):
        assert all(a[k] == b[k] for k in fields), (left, right, i)
    assert i == length


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=CONTROL.parent / "ls20_neural_replay")
    p.add_argument("--control-root", type=Path, default=CONTROL)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    a = p.parse_args()
    arms = {
        "neural_model": a.control_root,
        **dict.fromkeys(NEURAL_REPLAY_WINDOWS, a.root),
    }
    runs = []
    for seed in a.seeds:
        paths = {}
        lengths = {}
        for name, root in arms.items():
            path = root / "runs" / f"{name}_{seed}.json"
            meta = json.loads(path.read_text())
            assert (meta["variant"], meta["seed"], meta["method"]) == (
                name,
                seed,
                "learned_disagreement",
            )
            assert meta["settings"] == asdict(BASE) and meta["settings"]["hidden"] == 32
            assert (
                meta["generator_parameters"] == 7103
                and meta["world_model_parameters"] == 38170
            )
            assert meta["real_action_limit"] is None and meta["horizon"] == 25
            assert meta.get("replay_window") == NEURAL_REPLAY_WINDOWS.get(name)
            assert not meta.get("imitation_updates") and not meta.get(
                "imitated_programs"
            )
            paths[name] = path.with_suffix(".jsonl.gz")
            lengths[name] = meta["executions"]
            runs.append((meta, root))
        for name in NEURAL_REPLAY_WINDOWS:
            check_prefix(
                paths["neural_model"],
                paths[name],
                min(8, lengths["neural_model"], lengths[name]),
            )
        check_prefix(
            paths["neural_full_replay"],
            paths["neural_recent_replay"],
            min(136, lengths["neural_full_replay"], lengths["neural_recent_replay"]),
        )

    caps = {(m["cap"], m["wall_cap"]) for m, _ in runs}
    assert len(caps) == 1
    cap, _ = caps.pop()
    common = min((m["executions"] for m, _ in runs if m["first"] is None), default=cap)
    rows, winners = [], []
    for meta, root in runs:
        full, _, _, winner = inspect(meta, root, common, common)
        assert full["executions"] > 0 and full["executions"] <= cap
        if winner:
            winners.append((meta, winner))
        rows.append(
            {
                k: full[k]
                for k in (
                    "method",
                    "seed",
                    "executions",
                    "first_clear",
                    "stop",
                    "best_return",
                    "actions",
                    "wall_seconds",
                    "replays",
                    "world_model_updates",
                    "imagined",
                    "entries",
                    "level2_actions",
                )
            }
        )

    verified = verify_winners(winners, a.source, a.upstream)
    (a.root / "verified_winners.json").write_text(json.dumps(verified, indent=2) + "\n")
    write_csv(a.root / "per_seed.csv", rows)
    checkpoints = []
    for name in arms:
        group = [r for r in rows if r["method"] == name]
        for budget in sorted(
            {n for n in (512, 1024, 2048, 3072, common) if n <= common}
        ):
            solves = sum(
                r["first_clear"] is not None and r["first_clear"] <= budget
                for r in group
            )
            lo, hi = wilson(solves, len(group))
            checkpoints.append(
                dict(
                    method=name,
                    execution_budget=budget,
                    seeds=len(group),
                    seeds_solved=solves,
                    fraction=solves / len(group),
                    wilson95_low=lo,
                    wilson95_high=hi,
                )
            )
    write_csv(a.root / "success_by_budget.csv", checkpoints)
    print(
        f"Verified {len(verified)} level-2 clears across {len(rows)} searches. Common budget {common}."
    )


if __name__ == "__main__":
    main()
