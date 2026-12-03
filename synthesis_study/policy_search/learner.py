"""On-policy updates with terminal task reward for grammar-production trajectories."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .grammar import Construction


class ActorCritic(nn.Module):
    def __init__(self, size, cfg):
        super().__init__()
        self.bos = size
        self.embedding = nn.Embedding(size + 1, cfg["embedding"])
        self.gru = nn.GRU(cfg["embedding"], cfg["hidden"], batch_first=True)
        self.actor = nn.Linear(cfg["hidden"], size)
        self.value = nn.Linear(cfg["hidden"], 1)
        for layer in (self.actor, self.value):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, previous, hidden=None):
        state, hidden = self.gru(self.embedding(previous), hidden)
        return self.actor(state), self.value(state).squeeze(-1), hidden


@dataclass
class Batch:
    programs: list
    choices: torch.Tensor
    priors: torch.Tensor
    active: torch.Tensor
    old_logp: torch.Tensor
    old_value: torch.Tensor


@torch.no_grad()
def sample(policy, grammar, count, generator, *, paired_prefix=0, siblings=2):
    """When requested, groups of siblings share their first grammar choices."""
    if paired_prefix and (siblings < 1 or count % siblings):
        raise ValueError("The number of samples must be a multiple of the group size")
    trees = [Construction(grammar) for _ in range(count)]
    previous = torch.full((count, 1), policy.bos, dtype=torch.long)
    hidden = None
    choices, priors, masks, log_probs, values = [], [], [], [], []
    pad = np.full(policy.bos, -np.inf, dtype=np.float32)
    pad[0] = 0
    while any(t.holes for t in trees):
        active = torch.tensor([bool(t.holes) for t in trees])
        prior = torch.from_numpy(
            np.stack([t.log_prior() if t.holes else pad for t in trees])
        )
        logits, value, hidden = policy(previous, hidden)
        logp = (logits[:, 0] + prior).log_softmax(dim=-1)
        action = torch.multinomial(logp.exp(), 1, generator=generator)
        if len(choices) < paired_prefix:
            action = action[::siblings].repeat_interleave(siblings, dim=0)
        for t, i in zip(trees, action.flatten().tolist()):
            if t.holes:
                t.extend(i)
        choices.append(action[:, 0])
        priors.append(prior)
        masks.append(active)
        log_probs.append(logp.gather(1, action)[:, 0])
        values.append(value[:, 0])
        previous = action
    return Batch(
        [t.root for t in trees],
        *(torch.stack(v, dim=1) for v in (choices, priors, masks, log_probs, values)),
    )


def advantages(batch, returns, method, baseline, cfg):
    if method == "reinforce":
        return (returns[:, None] - baseline).expand_as(batch.old_value), None
    # Zero intermediate rewards; the terminal production receives the actual panel mean.
    adv = torch.zeros_like(batch.old_value)
    carry = torch.zeros_like(returns)
    next_value = torch.zeros_like(returns)
    continuing = torch.zeros_like(returns, dtype=torch.bool)
    for t in reversed(range(adv.shape[1])):
        active = batch.active[:, t]
        delta = (
            torch.where(continuing, cfg["discount"] * next_value, returns)
            - batch.old_value[:, t]
        )
        carry = torch.where(
            active,
            delta + cfg["discount"] * cfg["gae_lambda"] * continuing * carry,
            0.0,
        )
        adv[:, t] = carry
        next_value = batch.old_value[:, t]
        continuing = active
    return adv, adv + batch.old_value


def update(policy, optimizer, batch, adv, target, method, cfg, *, auxiliary_loss=None):
    bos = torch.full_like(batch.choices[:, :1], policy.bos)
    previous = torch.cat([bos, batch.choices[:, :-1]], dim=1)
    logits, value, _ = policy(previous)
    logits = logits + batch.priors
    logp = logits.log_softmax(dim=-1)
    chosen = logp.gather(-1, batch.choices.unsqueeze(-1)).squeeze(-1)[batch.active]
    weights = adv[batch.active]
    if method == "ppo":
        ratio = (chosen - batch.old_logp[batch.active]).exp()
        objective = torch.minimum(
            ratio * weights,
            ratio.clamp(1 - cfg["ppo_clip"], 1 + cfg["ppo_clip"]) * weights,
        )
    else:
        objective = chosen * weights
    entropy = -(logp.exp() * logp.masked_fill(~torch.isfinite(logp), 0)).sum(dim=-1)[
        batch.active
    ]
    loss = -objective.mean() - cfg["entropy_weight"] * entropy.mean()
    if auxiliary_loss is not None:
        loss = loss + auxiliary_loss
    if target is not None:
        loss = loss + cfg["value_weight"] * F.mse_loss(
            value[batch.active], target[batch.active]
        )
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(
        policy.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True
    )
    optimizer.step()
