"""Fit an internal world model from executions and use it during DSL construction."""

import argparse
import gzip
import json
from pathlib import Path
import random
import time
from dataclasses import dataclass

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import Task, load_game, make_dsl
from .exploration_model import Ensemble, imagine_components
from .study import DEST as BASELINE


DEST = BASELINE.parent / "ls20_exploration"
METHODS = ("random", "length", "frozen_disagreement", "learned_disagreement")
RANDOM_DURATION_METHOD = "learned_length_random_selection"
WARMUP = 16
PREFIX = 3
FAMILIES = 8
DEPLOYMENTS_PER_BATCH = 8


@dataclass(frozen=True)
class Settings:
    families: int = FAMILIES
    completions: int = 2
    ensemble_size: int = 5
    history_length: int = 2
    hidden: int = CONFIG["hidden"]
    member_rollouts: int = 0  # zero uses the original single consensus trajectory


def choose(scores, rng, completions=2):
    # Random tie order is generated independently of the scores in all four arms.
    order = rng.sample(range(len(scores)), len(scores))
    family_order = list(dict.fromkeys(i // completions for i in order))
    family = max(
        family_order, key=lambda k: sum(scores[completions * k : completions * (k + 1)])
    )
    return max((i for i in order if i // completions == family), key=scores.__getitem__)


def construction_advantages(batch, returns, families=FAMILIES, completions=2):
    scores = torch.tensor(returns, dtype=torch.float32).reshape(
        -1, families, completions
    )
    means = scores.mean(dim=2)
    other_families = (means.sum(dim=1, keepdim=True) - means) / (families - 1)
    prefix = (
        (means - other_families).repeat_interleave(completions, dim=1).reshape(-1, 1)
    )
    siblings = (
        scores.flip(dims=(2,))
        if completions == 2
        else (scores.sum(dim=2, keepdim=True) - scores) / (completions - 1)
    )
    suffix = (scores - siblings).reshape(-1, 1)
    adv = suffix.expand_as(batch.old_value).clone()
    adv[:, :PREFIX] = prefix
    return adv


def forecasts(programs, ensemble, horizon, member_rollouts, rng):
    if not member_rollouts:
        return [imagine_components(p, ensemble, horizon) for p in programs]
    results = []
    for program in programs:
        members = rng.sample(range(len(ensemble.members)), member_rollouts)
        paths = [
            imagine_components(program, ensemble, horizon, member) for member in members
        ]
        results.append(tuple(sum(values) / member_rollouts for values in zip(*paths)))
    return results


def run(
    game,
    grammar,
    learner,
    method,
    seed,
    cap,
    horizon,
    settings=Settings(),
    *,
    target_level=1,
    task=None,
    wall_seconds=None,
    trace_replay=False,
    replay_window=None,
    program_memory=None,
    model_factory=Ensemble,
):
    start = time.perf_counter()
    if cap is None and wall_seconds is None:
        raise ValueError("Specify an execution budget or a time budget")
    if replay_window is not None and (not trace_replay or replay_window < 1):
        raise ValueError("A replay window requires replay and a positive trace count")
    deadline = start + wall_seconds if wall_seconds is not None else float("inf")
    torch.manual_seed(seed)
    samples = torch.Generator().manual_seed(seed)
    ties = random.Random(seed + 101)
    policy = learner.ActorCritic(
        len(grammar.templates), dict(CONFIG, hidden=settings.hidden)
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=CONFIG["learning_rate"])
    if task is None:
        task = Task(game, grammar.dsl, target_level=target_level)
    if wall_seconds is not None:
        task.deadline = deadline
    ensemble = model_factory(
        seed + 907, settings.ensemble_size, settings.history_length
    )
    credit_rng = random.Random(seed + 7021)
    rollout_rng = random.Random(seed + 34567)
    pool_size = settings.families * settings.completions
    rollout_count = max(1, settings.member_rollouts)
    trains_on_duration = method in (
        "learned_length",
        RANDOM_DURATION_METHOD,
        "length_credit",
    )
    learns = trains_on_duration or method in (
        "learned_disagreement",
        "shuffled_credit",
        "predicted_reward",
        "learned_length_reward",
    )
    actions = sum(len(e["trace"]) for e in task.events)
    updates = proposals = imagined = imagined_steps = 0
    thinking = 0.0
    replay_draws = random.Random(seed + 43349)
    replay_bootstrap = random.Random(seed + 43711)
    replay_count = replay_steps = 0
    while (cap is None or len(task.events) < cap) and time.perf_counter() < deadline:
        count = (
            DEPLOYMENTS_PER_BATCH
            if cap is None
            else min(DEPLOYMENTS_PER_BATCH, cap - len(task.events))
        )
        batch = learner.sample(
            policy,
            grammar,
            count * pool_size,
            samples,
            paired_prefix=PREFIX,
            siblings=settings.completions,
        )
        proposals += len(batch.programs)
        returns = []
        for pos in range(count):
            if time.perf_counter() >= deadline:
                break
            start_index = pos * pool_size
            programs = batch.programs[start_index : start_index + pool_size]
            scoring_start = time.perf_counter()
            predictions = forecasts(
                programs, ensemble, horizon, settings.member_rollouts, rollout_rng
            )
            thinking += time.perf_counter() - scoring_start
            model_scores, lengths, predicted_rewards = map(list, zip(*predictions))
            imagined += len(lengths) * rollout_count
            imagined_steps += round(sum(lengths) * rollout_count)
            if method == "predicted_reward":
                model_scores = predicted_rewards
            elif method in ("learned_length_reward", "frozen_length_reward"):
                model_scores = [
                    r + n / horizon for r, n in zip(predicted_rewards, lengths)
                ]
            warmup = len(task.events) < WARMUP
            if warmup or method in ("random", RANDOM_DURATION_METHOD):
                scores = [0.0] * len(programs)
            elif method in ("length", "learned_length"):
                scores = lengths
            else:
                scores = model_scores
            choice = choose(scores, ties, settings.completions)
            training_scores = model_scores
            if trains_on_duration:
                training_scores = [length / horizon for length in lengths]
            elif method == "shuffled_credit":
                training_scores = credit_rng.sample(model_scores, len(model_scores))
            returns.extend(training_scores)
            if time.perf_counter() >= deadline:
                break
            real_return = task.evaluate_program(programs[choice])
            event = task.events[-1]
            actions += len(event["trace"])
            if wall_seconds is not None:
                event["elapsed_seconds"] = time.perf_counter() - start
            event.update(
                choice=choice,
                imagined_scores=model_scores,
                imagined_lengths=lengths,
                updates=updates,
            )
            if task.target_level > 1:
                event["imagined_rewards"] = predicted_rewards
            ensemble.learn(event["trace"])
            if trace_replay and len(task.events) % DEPLOYMENTS_PER_BATCH == 0:
                prior_count = len(task.events) - 1
                earliest = max(0, prior_count - replay_window) if replay_window else 0
                old = replay_draws.randrange(earliest, prior_count)
                historical_trace = task.events[old]["trace"]
                ensemble.learn(historical_trace, replay_rng=replay_bootstrap)
                event["replayed_execution"] = old + 1
                replay_steps += len(historical_trace)
                replay_count += 1
            if program_memory is not None:
                program_memory.observe(
                    event["program"], real_return, batch, start_index + choice
                )
            if event["success"]:
                break
        if (
            time.perf_counter() >= deadline
            or task.events[-1]["success"]
            or len(task.events) == cap
        ):
            break
        if learns and len(task.events) > WARMUP:
            adv = construction_advantages(
                batch, returns, settings.families, settings.completions
            )
            auxiliary = (
                program_memory.loss(policy) if program_memory is not None else None
            )
            learner.update(
                policy,
                optimizer,
                batch,
                adv,
                None,
                "reinforce",
                CONFIG,
                auxiliary_loss=auxiliary,
            )
            updates += 1
    events = task.events
    summary = dict(
        method=method,
        seed=seed,
        cap=cap,
        horizon=horizon,
        executions=len(events),
        first=len(events) if events and events[-1]["success"] else None,
        actions=actions,
        updates=updates,
        proposed=proposals,
        imagined=imagined,
        imagined_steps=imagined_steps,
        generator_parameters=sum(p.numel() for p in policy.parameters()),
        thinking_seconds=round(thinking, 6),
        seconds=round(time.perf_counter() - start, 6),
    )
    if isinstance(ensemble, Ensemble):
        summary["context_entries"] = sum(len(m.tables) for m in ensemble.members)
    else:
        summary.update(
            world_model_updates=ensemble.updates,
            world_model_training_examples=ensemble.examples,
            world_model_parameters=sum(
                p.numel() for m in ensemble.members for p in m.parameters()
            ),
        )
    if trace_replay:
        summary.update(trace_replays=replay_count, replayed_actions=replay_steps)
        if replay_window is not None:
            summary["replay_window"] = replay_window
    if program_memory is not None:
        summary.update(
            imitation_updates=program_memory.updates,
            imitated_programs=program_memory.draws,
        )
    return events, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=(*METHODS, RANDOM_DURATION_METHOD),
        default=METHODS,
    )
    parser.add_argument("--cap", type=int, default=512)
    parser.add_argument("--horizon", type=int, default=25)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    if args.cap < 1 or args.horizon < 1:
        parser.error("cap and horizon must be positive")
    torch.set_num_threads(1)
    game = load_game(args.source)
    out = args.out / "runs"
    out.mkdir(parents=True, exist_ok=True)
    with release(args.upstream):
        from ..policy_search import learner
        from ..policy_search.grammar import Grammar

        grammar = Grammar(make_dsl(), CONFIG)
        for seed in args.seeds:
            for i in range(len(args.methods)):
                method = args.methods[(i + seed) % len(args.methods)]
                events, summary = run(
                    game, grammar, learner, method, seed, args.cap, args.horizon
                )
                path = out / f"{method}_{seed}.jsonl.gz"
                with gzip.open(path.with_suffix(".tmp"), "wt") as file:
                    for event in events:
                        file.write(json.dumps(event, separators=(",", ":")) + "\n")
                path.with_suffix(".tmp").replace(path)
                path.with_suffix("").with_suffix(".json").write_text(
                    json.dumps(summary) + "\n"
                )
                print(method, seed, summary, flush=True)


if __name__ == "__main__":
    main()
