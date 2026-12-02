"""Additional controls for policy learning and the quality of model rollouts."""

import time
import numpy as np

from .baselines import sample
from .game import LIMIT, TOKENS


def gru(seed, run):
    import torch
    from ctf.reinforce import Constructor, Reinforce

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    network = Constructor(
        num_pred=1, num_act=TOKENS, sizes=(TOKENS,) * LIMIT, program_factory=tuple
    )
    learner = Reinforce(network=network)
    while run.available:
        run.proposals += 1
        learner.sample_and_update(run.execute)


def train_prefix_actor(model, actor, gen, run, deadline):
    """One-slot policy gradients averaged over shared hypothetical completions."""
    for _ in range(64):
        if time.perf_counter() >= deadline:
            return
        probs = actor.probs()
        program = sample(probs, gen)
        i = int(gen.integers(LIMIT))
        state = model.initial
        moved = False
        for depth, token in enumerate(program[:i]):
            nxt = model.advance(state, moved, token)
            run.model_steps += 1
            moved = nxt[0] != state[0]
            state = nxt
            if state[1] == model.targets:
                break
        if state[1] == model.targets:
            continue
        suffixes = [sample(probs, gen)[i + 1 :] for _ in range(2)]
        values = []
        for token in range(TOKENS):
            nxt = model.advance(state, moved, token)
            run.model_steps += 1
            values.append(
                sum(
                    model.rollout(nxt, nxt[0] != state[0], s, i + 1, run)
                    for s in suffixes
                )
                / len(suffixes)
            )
        # Exact gradient for a categorical policy over this estimated Q vector.
        values = np.asarray(values)
        actor.logits[i] += 0.25 * probs[i] * (values - probs[i] @ values)
