"""Reconstruct LS20 proposal pools, freeze three rankings, then execute every slot."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from itertools import islice
import json
from pathlib import Path
import random

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import Task, load_game, make_dsl
from .exploration import (
    DEPLOYMENTS_PER_BATCH,
    PREFIX,
    WARMUP,
    choose,
    construction_advantages,
)
from .exploration_model import imagine_components
from .level_two_summary import read
from .neural_dynamics import NeuralEnsemble
from .neural_replay_traces import one_thread
from .proposal_ablation import DEST as ABLATION

ROOT = ABLATION.parent / "ls20_neural_replay"
OUT = ABLATION.parent / "ls20_pool_ranking"
HORIZONS = (25, 50, 100)
SEEDS = range(5)
SIZE = 16


def archive(root, seed):
    return root / "runs" / f"neural_full_replay_{seed}.jsonl.gz"


def selected_pools(path, seed):
    rng = random.Random(703022 + seed)
    sample = set()
    for lo in (17, 1377, 2737):
        sample.update(rng.sample(range(lo, lo + 1360), 2))
    positives = {
        e["execution"]
        for e in read(path)
        if e["execution"] > WARMUP and any(t[3] for t in e["trace"])
    }
    return {
        n: [
            group
            for group, members in (
                ("random_sample", sample),
                ("original_choice_rewarded", positives),
            )
            if n in members
        ]
        for n in sorted(sample | positives)
    }


def ranking(scores, tie_order):
    # The search first selects a prefix using the sum over its two completions.
    families = list(dict.fromkeys(i // 2 for i in tie_order))
    families.sort(key=lambda f: sum(scores[2 * f : 2 * f + 2]), reverse=True)
    return [
        i
        for f in families
        for i in sorted(
            (j for j in tie_order if j // 2 == f), key=scores.__getitem__, reverse=True
        )
    ]


def freeze_pool(dsl, programs, model, event, groups, tie_state):
    rng = random.Random()
    rng.setstate(tie_state)
    order = rng.sample(range(SIZE), SIZE)
    forecasts = {}
    for horizon in HORIZONS:
        scores, lengths, rewards = map(
            list,
            zip(*(imagine_components(program, model, horizon) for program in programs)),
        )
        ranked = ranking(scores, order)
        rng.setstate(tie_state)
        assert ranked[0] == choose(scores, rng)
        if horizon == 25:
            assert (scores, lengths, rewards, ranked[0]) == (
                event["imagined_scores"],
                event["imagined_lengths"],
                event["imagined_rewards"],
                event["choice"],
            )
        forecasts[horizon] = dict(
            scores=scores,
            imagined_actions=lengths,
            predicted_returns=rewards,
            ranking=ranked,
        )
    return dict(
        execution=event["execution"],
        groups=groups,
        original_choice=event["choice"],
        programs=[dsl.parse_node_to_str(p) for p in programs],
        forecasts=forecasts,
    )


def prepare(job):
    seed, root, out, upstream = job
    one_thread()
    path = archive(root, seed)
    wanted = selected_pools(path, seed)
    events = read(path)
    torch.manual_seed(seed)
    draws = torch.Generator().manual_seed(seed)
    ties = random.Random(seed + 101)
    replay = random.Random(seed + 43711)
    history, pools = [], []
    updates = 0
    with release(upstream):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        dsl = make_dsl()
        grammar = Grammar(dsl, CONFIG)
        policy = learner.ActorCritic(len(grammar.templates), dict(CONFIG, hidden=32))
        optimizer = torch.optim.Adam(policy.parameters(), lr=CONFIG["learning_rate"])
        model = NeuralEnsemble(seed + 907)
        for start in range(0, max(wanted), DEPLOYMENTS_PER_BATCH):
            batch = learner.sample(
                policy,
                grammar,
                DEPLOYMENTS_PER_BATCH * SIZE,
                draws,
                paired_prefix=PREFIX,
                siblings=2,
            )
            returns = []
            for pos, e in enumerate(islice(events, DEPLOYMENTS_PER_BATCH)):
                n = start + pos + 1
                programs = batch.programs[pos * SIZE : (pos + 1) * SIZE]
                scores = e["imagined_scores"]
                state = ties.getstate()
                choice = choose(scores if n > WARMUP else [0.0] * SIZE, ties)
                assert (e["execution"], e["choice"], e["program"], e["updates"]) == (
                    n,
                    choice,
                    dsl.parse_node_to_str(programs[choice]),
                    updates,
                )
                if n in wanted:
                    pools.append(freeze_pool(dsl, programs, model, e, wanted[n], state))
                if n == max(wanted):
                    break
                returns.extend(scores)
                model.learn(e["trace"])
                if old := e.get("replayed_execution"):
                    model.learn(history[old - 1], replay_rng=replay)
                history.append(e["trace"])
            if (
                start + DEPLOYMENTS_PER_BATCH < max(wanted)
                and start + DEPLOYMENTS_PER_BATCH > WARMUP
            ):
                learner.update(
                    policy,
                    optimizer,
                    batch,
                    construction_advantages(batch, returns),
                    None,
                    "reinforce",
                    CONFIG,
                )
                updates += 1
    assert [p["execution"] for p in pools] == list(wanted)
    data = dict(
        seed=seed,
        archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        pools=pools,
    )
    target = out / "pools" / f"seed_{seed}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    tmp.replace(target)
    print(f"Verified and froze {len(pools)} pools for seed {seed}", flush=True)


def transitions(trace):
    history = ()
    for obs, action, after, reward, done in trace:
        yield history, obs, action, after, reward, done
        history = (history + ((obs, action),))[-4:]


def evaluate(seed, root, out, game, dsl):
    snapshot = out / "pools" / f"seed_{seed}.json"
    manifest = json.loads(snapshot.read_text())
    signature = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    path = archive(root, seed)
    assert manifest["archive_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    pools = {p["execution"]: p for p in manifest["pools"]}
    log = out / "executions" / f"seed_{seed}.jsonl.gz"
    # Each completed candidate is a gzip member so a clean restart can skip it.
    old = list(read(log)) if log.exists() else []
    assert all(r["snapshot_sha256"] == signature for r in old)
    task = Task(game, dsl, target_level=2, action_limit=None)
    seen = set()
    count = 0
    for e in read(path):
        n = e["execution"]
        if n in pools:
            p = pools[n]
            for slot, code in enumerate(p["programs"]):
                if count < len(old):
                    r = old[count]
                    assert (r["decision"], r["slot"], r["program"]) == (n, slot, code)
                else:
                    ret = task.evaluate_program(dsl.parse_str_to_node(code))
                    actual = task.events[-1]
                    trace = actual["trace"]
                    assert actual["program"] == code and ret == sum(t[3] for t in trace)
                    r = dict(
                        seed=seed,
                        decision=n,
                        slot=slot,
                        program=code,
                        snapshot_sha256=signature,
                        real_return=ret,
                        success=actual["success"],
                        stop_reason=actual["stop_reason"],
                        trace=trace,
                        new_transitions=len(set(transitions(trace)) - seen),
                        new_transitions_first25=len(
                            set(transitions(trace[:25])) - seen
                        ),
                    )
                    with gzip.open(log, "at") as f:
                        f.write(json.dumps(r, separators=(",", ":")) + "\n")
                if slot == p["original_choice"]:
                    assert r["program"] == e["program"] and r["success"] == e["success"]
                    assert r["stop_reason"] == e["stop_reason"]
                    assert list(map(tuple, r["trace"])) == list(map(tuple, e["trace"]))
                count += 1
        if n == max(pools):
            break
        seen.update(transitions(e["trace"]))
    assert count == len(pools) * SIZE and len(old) <= count
    print(
        f"Seed {seed}: {len(task.events)} new executions, {count} total diagnostic executions",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "evaluate"))
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.phase == "prepare":
        (a.out / "pools").mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=a.workers, max_tasks_per_child=1) as pool:
            list(pool.map(prepare, [(s, a.root, a.out, a.upstream) for s in SEEDS]))
    else:
        if a.source is None:
            p.error("evaluate requires --source")
        if not all((a.out / "pools" / f"seed_{s}.json").exists() for s in SEEDS):
            p.error("prepare all five seeds before executing candidates")
        (a.out / "executions").mkdir(parents=True, exist_ok=True)
        game = load_game(a.source)
        with release(a.upstream):
            dsl = make_dsl()
            for seed in SEEDS:
                evaluate(seed, a.root, a.out, game, dsl)


if __name__ == "__main__":
    main()
