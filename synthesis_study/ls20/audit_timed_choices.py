"""Reconstruct every candidate pool in the timed run without opening the game."""

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

import torch

from ..policy_search.study import CONFIG
from ..upstream import release
from .environment import make_dsl
from .exploration import (
    DEPLOYMENTS_PER_BATCH,
    PREFIX,
    WARMUP,
    choose,
    construction_advantages,
)
from .exploration_model import Ensemble, imagine_components
from .level_two import METHODS
from .level_two_summary import read


def audit(summary):
    from ..policy_search import learner
    from ..policy_search.grammar import Grammar

    meta = json.loads(summary.read_text())
    assert meta["variant"] == "disagreement4" and meta["cap"] is None
    seed = meta["seed"]
    torch.manual_seed(seed)
    draws = torch.Generator().manual_seed(seed)
    ties = random.Random(seed + 101)
    grammar_class = Grammar
    if meta.get("grammar") == "cyclic":
        from .cold_start_grammar import CyclicGrammar

        grammar_class = CyclicGrammar
    grammar = grammar_class(make_dsl(), CONFIG)
    _, settings = METHODS[meta["variant"]]
    model = Ensemble(seed + 907, settings.ensemble_size, settings.history_length)
    actor = learner.ActorCritic(
        len(grammar.templates), dict(CONFIG, hidden=settings.hidden)
    )
    optimizer = torch.optim.Adam(actor.parameters(), lr=CONFIG["learning_rate"])
    pool = settings.families * settings.completions
    assert meta["imagined"] % pool == 0
    assert meta["imagined"] // pool - meta["executions"] in (0, 1)
    verified = updates = scored = proposed = imagined_actions = 0
    events = read(summary.with_suffix(".jsonl.gz"))
    while proposed < meta["proposed"]:
        # The wall-limited search generated full batches even in its final minute.
        batch = learner.sample(
            actor,
            grammar,
            DEPLOYMENTS_PER_BATCH * pool,
            draws,
            paired_prefix=PREFIX,
            siblings=settings.completions,
        )
        proposed += len(batch.programs)
        batch_scores = []
        for pos in range(
            min(DEPLOYMENTS_PER_BATCH, (meta["imagined"] - scored) // pool)
        ):
            programs = batch.programs[pos * pool : (pos + 1) * pool]
            scores, lengths, rewards = map(
                list,
                zip(*(imagine_components(p, model, meta["horizon"]) for p in programs)),
            )
            choice = choose(
                scores if verified >= WARMUP else [0] * pool, ties, settings.completions
            )
            batch_scores.extend(scores)
            scored += len(programs)
            imagined_actions += sum(lengths)
            if verified == meta["executions"]:
                # The deadline can expire between scoring a pool and entering the game.
                assert scored == meta["imagined"] and proposed == meta["proposed"]
                break
            # Read the archive only after the proposals, forecasts, and choice exist.
            event = next(events)
            verified += 1
            assert (event["execution"], event["updates"], event["choice"]) == (
                verified,
                updates,
                choice,
            )
            assert (
                grammar.dsl.parse_node_to_str(programs[choice]) == event["program"]
            ), verified
            assert (scores, lengths, rewards) == (
                event["imagined_scores"],
                event["imagined_lengths"],
                event["imagined_rewards"],
            ), verified
            model.learn(event["trace"])
        if verified > WARMUP and proposed < meta["proposed"]:
            assert len(batch_scores) == DEPLOYMENTS_PER_BATCH * pool
            adv = construction_advantages(
                batch, batch_scores, settings.families, settings.completions
            )
            learner.update(actor, optimizer, batch, adv, None, "reinforce", CONFIG)
            updates += 1
        if verified % 2048 == 0:
            print(f"Verified choices through execution {verified}", flush=True)
    contexts = sum(len(m.tables) for m in model.members)
    assert verified == meta["executions"]
    assert next(events, None) is None
    assert (updates, proposed, scored, imagined_actions, contexts) == tuple(
        meta[k]
        for k in (
            "updates",
            "proposed",
            "imagined",
            "imagined_steps",
            "context_entries",
        )
    )
    return dict(
        verified_choices=verified,
        scored_candidates=scored,
        scored_candidates_in_undeployed_pools=scored - verified * pool,
        sampled_candidates=proposed,
        constructor_updates=updates,
        imagined_actions=imagined_actions,
        final_context_entries=contexts,
        new_environment_executions=0,
    )


def audit_renamed_inputs(summary):
    """Change the names of all sensor bits and actions on both sides of the model."""
    meta = json.loads(summary.read_text())
    settings = METHODS[meta["variant"]][1]
    model = Ensemble(
        meta["seed"] + 907, settings.ensemble_size, settings.history_length
    )
    dsl = make_dsl()
    # Both cycles are bijections. No feature or action keeps its original name.
    labels = {f"changedColor{i}": f"changedColor{(i + 7) % 16}" for i in range(16)}
    actions = {f"action{i}": f"action{i % 4 + 1}" for i in range(1, 5)}
    labels.update(actions)

    @lru_cache(maxsize=None)
    def permute(obs):
        return ((obs << 7) | (obs >> 9)) & 65535

    verified = 0
    for e in read(summary.with_suffix(".jsonl.gz")):
        code = " ".join(labels.get(token, token) for token in e["program"].split())
        score, length, reward = imagine_components(
            dsl.parse_str_to_node(code), model, meta["horizon"]
        )
        choice = e["choice"]
        assert (score, length, reward) == tuple(
            e[k][choice]
            for k in ("imagined_scores", "imagined_lengths", "imagined_rewards")
        ), e["execution"]
        model.learn(
            [
                (permute(before), actions[action], permute(after), r, done)
                for before, action, after, r, done in e["trace"]
            ]
        )
        verified += 1
    assert verified == meta["executions"]
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with release(args.upstream):
        result = audit(args.summary)
        result["matched_selected_forecasts_after_relabeling"] = audit_renamed_inputs(
            args.summary
        )
    (args.summary.parent / "choice_audit.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)
