"""Amortized constructor arms for the trace-vs-outcome and RL-vs-supervised study.

The constructor is a per-host policy g_theta(fp) -> distribution over exploits,
shared across all targets (the amortization). A playbook for a target is the
per-host plan sampled (train) or argmax'd (deploy) from g_theta on the recon'd
fingerprints. "Real executions" = target deployments (the scarce resource);
gradient steps / replay are free.

Arms (all sample the same way and deploy the same way; they differ only in how
they turn an execution into a parameter update):
  * outcome          -- sees only the binary flag; terminal REINFORCE credits
                        every host equally (cannot attribute a failure).
  * trace            -- per-host policy-gradient credit + supervised aux CE on the
                        confirmed landed prefix.
  * trace_noaux      -- per-host policy-gradient credit only (landed hosts get
                        positive, the suspect stop host gets negative).
  * trace_posonly    -- MECHANISM arm: per-host credit on landed hosts only; the
                        suspect gets NO gradient. Isolates whether the suspect's
                        negative (exploration) signal is the source of RL's edge.
  * trace_supervised -- pure supervised: a replay buffer of all confirmed clean
                        (fingerprint->exploit) labels, trained several steps per
                        round; NO policy gradient, NO suspect. The strong,
                        fair supervised baseline (Gate 1).

Requires torch (not installed in the authoring sandbox; run on your env).
"""
from __future__ import annotations

import random
from statistics import mean, pstdev

import torch
from torch import nn
from torch.distributions import Categorical

from net_g import GroundTruthG, D_BITS, NUM_EXPLOITS, random_fingerprint
from net_env import Target, evaluate

ARMS = ("outcome", "trace", "trace_noaux", "trace_posonly", "trace_supervised")
RL_ARMS = ("outcome", "trace", "trace_noaux", "trace_posonly")


def fp_feats(fp: int, d: int = D_BITS):
    return [1.0 if (fp >> b) & 1 else -1.0 for b in range(d)]


class PolicyG(nn.Module):
    def __init__(self, d_bits=D_BITS, num_exploits=NUM_EXPLOITS, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_bits, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_exploits))

    def forward(self, feats):
        return self.net(feats)


def g_accuracy(policy, g, fps):
    """Fraction of fingerprints where argmax g_theta == g(fp). Reliability-free."""
    policy.eval()
    with torch.no_grad():
        preds = policy(torch.tensor([fp_feats(fp) for fp in fps])).argmax(dim=1)
    policy.train()
    return sum(int(preds[i]) == g(fp) for i, fp in enumerate(fps)) / len(fps)


def train(arm, g, reliability=0.8, n_hosts=4, updates=500, batch=32, lam=1.0,
          lr=1e-3, sup_lr=None, sup_steps=5, sup_batch=64, seed=0,
          train_pool=None, g_fps=None, eval_every=20, d=D_BITS):
    assert arm in ARMS
    torch.manual_seed(seed)
    rng = random.Random(seed)
    pool = train_pool if train_pool is not None else list(range(1 << d))
    g_fps = g_fps if g_fps is not None else list(range(1 << d))
    policy = PolicyG(d_bits=d)
    opt = torch.optim.Adam(policy.parameters(), lr=(sup_lr or lr) if arm == "trace_supervised" else lr)
    base = 0.0
    label_buf = {}                      # supervised replay: fingerprint -> confirmed exploit
    executions = 0
    curve = []

    for update in range(1, updates + 1):
        targets = [Target(tuple(rng.choice(pool) for _ in range(n_hosts)), reliability)
                   for _ in range(batch)]
        feats, offsets = [], []
        for t in targets:
            offsets.append(len(feats))
            feats.extend(fp_feats(fp) for fp in t.fingerprints)
        offsets.append(len(feats))

        if arm == "trace_supervised":
            # sample a plan just to deploy and harvest clean labels (no grad here)
            with torch.no_grad():
                actions = Categorical(logits=policy(torch.tensor(feats))).sample()
            for ti, t in enumerate(targets):
                s = offsets[ti]
                plan = tuple(int(a) for a in actions[s:s + t.num_hosts])
                r = evaluate(plan, t, g, seed=rng.randrange(1 << 30))
                executions += 1
                for k in range(r.stop_depth):          # landed => g-correct (clean label)
                    label_buf[t.fingerprints[k]] = plan[k]
            items = list(label_buf.items())            # replay: several CE steps on the buffer
            for _ in range(sup_steps):
                mb = random.sample(items, min(sup_batch, len(items)))
                x = torch.tensor([fp_feats(fp) for fp, _ in mb])
                y = torch.tensor([e for _, e in mb])
                loss = nn.functional.cross_entropy(policy(x), y)
                opt.zero_grad(); loss.backward(); opt.step()
        else:
            logits = policy(torch.tensor(feats))
            dist = Categorical(logits=logits)
            actions = dist.sample()
            logp = dist.log_prob(actions)
            pg_terms, aux_idx, rewards = [], [], []
            for ti, t in enumerate(targets):
                s, e = offsets[ti], offsets[ti + 1]
                plan = tuple(int(a) for a in actions[s:e])
                r = evaluate(plan, t, g, seed=rng.randrange(1 << 30))
                executions += 1
                if arm == "outcome":
                    adv = (1.0 if r.success else 0.0) - base
                    for j in range(s, e):
                        pg_terms.append(logp[j] * adv)
                    rewards.append(1.0 if r.success else 0.0)
                else:
                    attempted = r.stop_depth + (0 if r.success else 1)
                    for k in range(min(attempted, t.num_hosts)):
                        landed = 1.0 if k < r.stop_depth else 0.0
                        rewards.append(landed)                       # suspect counts toward baseline
                        if arm == "trace_posonly" and not landed:
                            continue                                 # suspect gets NO gradient
                        pg_terms.append(logp[s + k] * (landed - base))
                        if landed and arm == "trace":
                            aux_idx.append(s + k)
            pg_loss = -torch.stack(pg_terms).mean() if pg_terms else logits.sum() * 0.0
            aux_loss = (nn.functional.cross_entropy(logits[torch.tensor(aux_idx)], actions[torch.tensor(aux_idx)])
                        if aux_idx else logits.sum() * 0.0)
            loss = pg_loss + lam * aux_loss
            opt.zero_grad(); loss.backward(); opt.step()
            if rewards:
                base = 0.95 * base + 0.05 * (sum(rewards) / len(rewards))

        if update % eval_every == 0 or update == updates:
            curve.append((executions, g_accuracy(policy, g, g_fps)))
    return policy, curve


def exec_to(arm, g, threshold=0.95, seed=0, **kw):
    """Real executions until g-accuracy >= threshold (censored at the budget)."""
    _, c = train(arm, g, seed=seed, **kw)
    for ex, acc in c:
        if acc >= threshold:
            return ex
    return c[-1][0]


def _ci(xs):
    m = mean(xs)
    se = (pstdev(xs) / len(xs) ** 0.5) if len(xs) > 1 else 0.0
    return m, m - 1.96 * se, m + 1.96 * se


def main():
    g = GroundTruthG(order=3, seed=1)
    chance = 1.0 / NUM_EXPLOITS
    SEEDS = list(range(5))

    # (1) g-accuracy vs executions (coverage regime): all arms, incl. mechanism arm.
    print(f"(1) g-accuracy vs executions (order 3, reliability 0.8, N=4; chance={chance:.2f}):")
    for arm in ("outcome", "trace_noaux", "trace_posonly", "trace_supervised"):
        _, c = train(arm, g, reliability=0.8, n_hosts=4, updates=500, seed=0)
        print(f"  {arm:>16}: " + ", ".join(f"{ex}:{a:.2f}" for ex, a in c[::5]))

    # (2) GATE 2 — multi-seed, paired within-seed CI on supervised/RL execution ratio.
    print(f"\n(2) RL vs supervised — execs to g-acc 0.95, {len(SEEDS)} seeds, paired ratio CI (N=4):")
    print(f"{'rel':>5} {'RL median':>10} {'sup median':>11} {'sup/RL ratio [95% CI]':>26}")
    for rel in (1.0, 0.8, 0.6):
        rl = [exec_to("trace_noaux", g, reliability=rel, n_hosts=4, updates=700, seed=s) for s in SEEDS]
        sup = [exec_to("trace_supervised", g, reliability=rel, n_hosts=4, updates=700, seed=s) for s in SEEDS]
        ratios = [sup[i] / rl[i] for i in range(len(SEEDS))]
        m, lo, hi = _ci(ratios)
        sep = "RL faster (CI>1)" if lo > 1.0 else ("overlaps 1" if hi >= 1.0 else "sup faster")
        print(f"{rel:>5} {sorted(rl)[len(rl)//2]:>10} {sorted(sup)[len(sup)//2]:>11} "
              f"{m:>8.2f} [{lo:.2f}, {hi:.2f}]  {sep}")

    # (2b) mechanism: does dropping the suspect collapse RL toward supervised?
    print("\n(2b) mechanism — execs to g-acc 0.95 (reliability 1.0, N=4, per seed):")
    for arm in ("trace_noaux", "trace_posonly", "trace_supervised"):
        xs = [exec_to(arm, g, reliability=1.0, n_hosts=4, updates=700, seed=s) for s in SEEDS]
        print(f"  {arm:>16}: median {sorted(xs)[len(xs)//2]}  (seeds {xs})")

    # (3) GATE 3 — GENERALIZATION: train on a fingerprint subset, test on held-out fps.
    allfp = list(range(1 << D_BITS)); random.Random(0).shuffle(allfp)
    cut = int(0.6 * len(allfp))
    train_pool, heldout_fps = allfp[:cut], allfp[cut:]
    print(f"\n(3) generalization — held-out-fingerprint g-accuracy (train on {cut}/{len(allfp)} fps, "
          f"order 3; chance={chance:.2f}):")
    for arm in ("outcome", "trace_noaux", "trace_supervised"):
        accs = [train(arm, g, reliability=0.8, n_hosts=4, updates=600, seed=s,
                      train_pool=train_pool, g_fps=heldout_fps)[1][-1][1] for s in SEEDS]
        m, lo, hi = _ci(accs)
        print(f"  {arm:>16}: held-out g-acc {m:.2f} [{lo:.2f}, {hi:.2f}]")

    # (4) failure-rate control — gap tracks failure rate, not just length (outcome vs trace).
    print("\n(4) failure-rate control — execs to g-acc 0.95 (outcome vs trace_noaux, 3 seeds):")
    for label, n, rel in (("short+unreliable N=2 r=0.6", 2, 0.6),
                          ("long+reliable   N=6 r=0.97", 6, 0.97)):
        oc = [exec_to("outcome", g, reliability=rel, n_hosts=n, updates=800, seed=s) for s in range(3)]
        tr = [exec_to("trace_noaux", g, reliability=rel, n_hosts=n, updates=800, seed=s) for s in range(3)]
        print(f"  {label}: outcome median {sorted(oc)[1]}, trace median {sorted(tr)[1]}")


if __name__ == "__main__":
    main()
