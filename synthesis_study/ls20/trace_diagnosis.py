"""Replay the actual decision-time models and test alternatives from sampled proposal pools."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import random

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import Task, load_game, make_dsl
from .exploration import (
    DEST as ORIGINAL,
    DEPLOYMENTS_PER_BATCH,
    FAMILIES,
    PREFIX,
    WARMUP,
    choose,
    construction_advantages,
)
from .exploration_model import Ensemble, Rollout
from .exploration_summary import read_events
from .scale import DEST, EXIT, ScreenRecorder


def imagined_trace(program, ensemble):
    env = Rollout(ensemble, 25)
    steps = []
    for node in program.run_generator(env):
        steps.append((str(node.name), env.obs))
        if env.done:
            break
    return steps, env.bonus + env.value


def real_trace_score(trace, model):
    seen = set()
    history = ()
    score = 0.0
    for step, (obs, action, _, _, _) in enumerate(trace[:25]):
        key = (history, obs, action)
        prediction, bonus = model.predict(*key)
        if key not in seen:
            score += 0.97**step * bonus
            seen.add(key)
        score += prediction[1]
        history = (history + ((obs, action),))[-2:]
    return score


def landmarks(path):
    distances = [
        abs(x - EXIT[0]) + abs(y - EXIT[1])
        for p in path
        if p
        for x, y, match in [p]
        if match
    ]
    return dict(
        key=bool(distances),
        corridor=any(p and p[2] and p[0] == EXIT[0] and p[1] <= 4 for p in path),
        closest=min(distances, default=None),
    )


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare_pool(programs, model, game, dsl, event, tie_state, seed):
    recorder = ScreenRecorder(game)
    task = Task(recorder, dsl)
    rows = []
    true_scores = []
    for idx, program in enumerate(programs):
        imagined, score = imagined_trace(program, model)
        assert len(imagined) == event["imagined_lengths"][idx]
        assert abs(score - event["imagined_scores"][idx]) < 1e-10
        task.evaluate_program(program)
        actual = task.events[-1]
        trace = actual["trace"]
        if idx == event["choice"]:
            assert actual["program"] == event["program"] and trace == [
                tuple(t) for t in event["trace"]
            ]
        actual_pairs = [(t[1], t[2]) for t in trace[:25]]
        true_score = real_trace_score(trace, model)
        true_scores.append(true_score)
        rows.append(
            dict(
                seed=seed,
                execution=event["execution"],
                index=idx,
                program=actual["program"],
                imagined_score=score,
                real_trace_score=true_score,
                actions=len(trace),
                exact=imagined == actual_pairs,
                success=actual["success"],
                **landmarks(recorder.paths[-1]),
            )
        )

    def select(values):
        rng = random.Random(0)
        rng.setstate(tie_state)
        return choose(values, rng)

    assert select(event["imagined_scores"]) == event["choice"]
    hindsight = select(true_scores)
    unranked = select([0.0] * len(programs))
    for row in rows:
        row.update(
            selected=row["index"] == event["choice"],
            real_trace_choice=row["index"] == hindsight,
            random_choice=row["index"] == unranked,
        )
    return rows


def diagnose(seed, game, grammar, learner):
    events = read_events(ORIGINAL, "learned_disagreement", seed)
    model = Ensemble(seed + 907)
    torch.manual_seed(seed)
    samples = torch.Generator().manual_seed(seed)
    ties = random.Random(seed + 101)
    policy = learner.ActorCritic(len(grammar.templates), CONFIG)
    optimizer = torch.optim.Adam(policy.parameters(), lr=CONFIG["learning_rate"])
    pick = random.Random(seed + 5909)
    # Four decisions in each successive 64-execution block; exclude random warm-up.
    selected = {
        i
        for lo in range(0, 512, 64)
        for i in pick.sample(range(max(WARMUP, lo), lo + 64), 4)
    }
    rows = []
    for start in range(0, len(events), DEPLOYMENTS_PER_BATCH):
        batch = learner.sample(
            policy,
            grammar,
            DEPLOYMENTS_PER_BATCH * FAMILIES * 2,
            samples,
            paired_prefix=PREFIX,
        )
        returns = []
        for j in range(DEPLOYMENTS_PER_BATCH):
            i = start + j
            e = events[i]
            programs = batch.programs[j * FAMILIES * 2 : (j + 1) * FAMILIES * 2]
            assert grammar.dsl.parse_node_to_str(programs[e["choice"]]) == e["program"]
            if i in selected:
                rows.extend(
                    compare_pool(
                        programs, model, game, grammar.dsl, e, ties.getstate(), seed
                    )
                )
            scores = e["imagined_scores"]
            assert (
                choose(scores if i >= WARMUP else [0.0] * len(scores), ties)
                == e["choice"]
            )
            returns.extend(scores)
            model.learn(e["trace"])
        if WARMUP < start + DEPLOYMENTS_PER_BATCH < len(events):
            adv = construction_advantages(batch, returns)
            learner.update(policy, optimizer, batch, adv, None, "reinforce", CONFIG)
    assert len(rows) == len(selected) * 2 * FAMILIES
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    game = load_game(args.source)
    out = DEST / "decision_audit"
    out.mkdir(parents=True, exist_ok=True)
    with release(args.upstream):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        grammar = Grammar(make_dsl(), CONFIG)
        for seed in args.seeds:
            rows = diagnose(seed, game, grammar, learner)
            with gzip.open(out / f"seed_{seed}.jsonl.gz", "wt") as f:
                for row in rows:
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")
            print(
                f"Verified seed {seed}: {len(rows)} independent candidate executions",
                flush=True,
            )


if __name__ == "__main__":
    main()
