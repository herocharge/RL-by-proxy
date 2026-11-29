# RL by Proxy — Results Summary

A running account of what we've tried, what worked, and what didn't. The headline:
**the categorical and amortization results are solid, but every fair test says the
problem does not need (or benefit from) policy-gradient RL** — it is solved by
amortized supervised learning plus a greedy deploy rule.

## The project
RL by proxy: a learner is trained in simulation and, given cheap reconnaissance of
a new target, constructs a deployable "playbook" (a per-host exploit choice) that
chains exploits to break into the target — reusing what it learned across past
targets instead of searching each one cold. Real executions (deployments) are the
scarce resource.

## The environment (`net_g.py`, `net_env.py`)
- A **target** is a linear chain of hosts; each host has a `d`-bit **fingerprint**.
- The exploit that works on a host is `g(fingerprint)`, a mapping **fixed across the
  whole distribution** that the learner must learn. `g` is parity-based; its
  complexity is a knob (`order`).
- Execution is **stochastic**: the correct exploit lands only with probability
  `reliability`; a non-landing host stops the run. The result exposes the **stop
  depth** (failure localization: hosts before the stop are confirmed correct).
- **recon** reveals fingerprint bits with probability `coverage` (the partial-
  observability knob).

Validated (tests pass): the `order` knob controls learnability (nearest-neighbor
learns `g` at low order, fails at high order); knowing the right exploit is
necessary but not sufficient (stochastic); failure rate (chain length) and
stop-host ambiguity (reliability) are separable knobs.

---

## What we tried, in order

### 1. Signal check — does the trace carry information? (`net_signal_check.py`)
**Setup:** a GF(2) learner (its class matches `g`, so this isolates *label
efficiency*, not learnability). Outcome-supervision (labels only from full
successes) vs trace-supervision (also the confirmed landed prefix of failures).

**Result — SUCCESS.** The trace's value is **failure localization**, and it fires
on the interaction, not a freebie:
- advantage scales with failure rate: **2×→120×** over chain length 2→6; **6×→51×**
  as reliability drops 1.0→0.6;
- collapses to ~0 once the learner masters `g`;
- the stop-host "suspect" label is clean only at reliability 1.0 and **~99%
  ambiguous below** — the genuinely non-recoverable part.

### 2. The constructor + the decision gate (`net_constructor.py`)
**Setup:** a shared per-host policy `g_θ(fingerprint)`. Arms: `outcome` (terminal
REINFORCE), `trace`/`trace_noaux` (per-host policy-gradient credit ± aux loss),
`trace_posonly` (mechanism arm, no suspect), `trace_supervised` (**strong**: replay
buffer of all clean labels + multi-step cross-entropy, LR-tunable). Metric:
reliability-free `g`-accuracy, multi-seed with paired CIs.

**Results:**
- **SUCCESS (categorical):** `outcome` stays at chance (~0.33); every trace method
  reaches **1.00** `g`-accuracy. Observing the trace is the difference between
  learning `g` and not. The trace arm hits the oracle success ceiling
  (`0.8⁴ = 0.41` at reliability 0.8, N=4), i.e. it learned `g` essentially perfectly.
- **SUCCESS (generalization/amortization):** trained on 60% of fingerprints, the
  supervised constructor reaches **1.00** held-out `g`-accuracy (RL arm 0.72); it
  *generalizes* `g` to unseen fingerprints.
- **FAILURE (for RL):** once the supervised baseline is made **fair and strong**
  (replay + LR sweep), **supervised beats RL decisively** — `sup/RL` execution
  ratio **0.16 [0.12, 0.20]** at reliability 1.0 and **0.22 [0.17, 0.27]** at 0.8
  (supervised ~4–6× faster, CIs clear of 1), and it generalizes better (1.00 vs
  0.72). An earlier single-seed run had shown RL ~1.4× *faster*; that was a
  **weak-baseline artifact** that the strong baseline (Gate 1) reversed.
- **Mechanism:** the suspect's negative signal does help *within* RL
  (`trace_noaux` 8960 < `trace_posonly` 15360), but supervised (1280) wins without
  it — so the mechanism is real but moot.

### 3. Deploy-niche diagnostic — oracle prior (`net_deploy_diagnostic.py`)
**Setup:** on new targets under partial recon, three hand-coded deploy policies
(one-shot, greedy-retry, ambiguity-aware-retry), each **given the oracle Bayes
prior** (candidate set from `g`'s true structure). find-cost = executions to an
all-correct plan.

**Result — FAILURE (for RL), with a caveat.** Partial recon does create genuine
per-target uncertainty (one-shot is censored once coverage < 1). But **greedy is
near-optimal**: the ambiguity-aware policy is *worse* at every coverage/reliability
(`P2 − P3` = −6 … −20 at 4 exploits, **−43 … −84 at 16 exploits** — a bigger
exploit space makes greedy *more* dominant). **Caveat (valid):** all policies were
handed the oracle prior, which *is* the thing an RL agent would have to learn — so
this only shows the sequential-ordering *residual* is greedy-solvable, not that RL
is unnecessary.

### 4. Amortized vs cold — learned prior (`net_amortized_vs_cold.py`)
**Setup:** the fix for #3's caveat. The prior is **learned** (GF(2), one-time
`C_train` = **21** executions), not gifted. Amortized (learned-prior greedy deploy)
vs cold per-instance search (no prior). find-cost on new targets, swept over
coverage.

**Result — MIXED.**
- **SUCCESS (amortization / the README RQ1):** the learned prior **beats cold
  per-instance search** — up to **7× fewer deploy executions per target** for a
  one-time cost of 21.
- **FAILURE (for RL):** the advantage is **largest at high coverage and vanishes at
  low coverage** (7.0× at coverage 1.0 → **1.0× at coverage 0.25**) — the opposite
  of where an RL niche was hoped; where recon is sparse, the prior is uninformative
  and amortized = cold. And the winning method is **supervised prior + greedy**,
  neither component RL.

---

## What survives (robust successes)
1. **Trace ≫ outcome (categorical).** Observing the execution trace (per-host
   failure localization) is the difference between learning `g` and not; outcome-
   only feedback stays at chance. Robust across seeds; the gap also opens at short
   chains with low reliability (failure-rate-driven, not length-driven).
2. **Amortization beats per-instance.** A learned, recon-conditioned prior solves
   new targets with far fewer real executions than cold search (7× at informative
   recon, tiny one-time training cost).
3. **The constructor generalizes `g`** to unseen fingerprints (held-out accuracy
   1.00), so "learn once, solve new targets" is real.
4. **The trace's value is failure localization**, and the advantage scales with the
   failure rate and collapses as competence rises — a clean, characterized effect.

## What failed (for the RL-method goal)
1. **Supervised beats RL at learning `g`** — ~4–6× more sample-efficient and
   generalizes better, once the supervised baseline is fair and strong.
2. **Greedy beats sequential policies at deploy** — given a prior (oracle or
   learned), simple greedy cycling is near-optimal; sophistication hurts, and more
   so with a larger exploit space.
3. **The amortization win is supervised + greedy, not RL**, and it disappears in the
   low-coverage regime where an RL niche was hoped.

**Bottom line:** the linear, per-host-**decomposable** problem (each host's correct
exploit is a function of its own fingerprint, independent of the rest) is solved by
amortized supervision + greedy search. There is no tested regime where policy-
gradient RL is the necessary or best tool.

## Two methodological lessons (worth featuring in the writeup)
- **Baseline strength decides the result.** A weak online-supervised baseline made
  RL look ~1.4× better; a strong replay-buffer baseline reversed it to RL losing
  4–6×. Same lesson, both directions: gifting or starving the baseline fabricates a
  result either way.
- **Verify the regime before building the method.** The signal check, the
  generalization gate, and the deploy diagnostic each caught a dead end cheaply,
  before a full learned method was built on top of it.

## Where RL could still genuinely live (untested)
Every failure above shares one cause: the task is **per-host decomposable**, so
there is no temporal credit assignment for RL to do. RL would be *necessary* only if
the decomposition is broken — a **history-dependent / stateful MDP** (the exploit
that works at a host depends on the path taken, not just its local fingerprint).
This is a real environment redesign (deferred throughout on scope grounds); it is
now the only untested route to a problem that structurally requires RL. It is not
guaranteed to yield an RL win, and would need the same discipline: first prove no
decomposable policy can solve it, then build the recurrent method against the strong
supervised + greedy baselines.

## Status of the code
- Environment + structure + validation: `net_g.py`, `net_env.py`, `tests/test_net.py` (pass).
- Signal check: `net_signal_check.py` (torch-free).
- Constructor + all arms + decision gate: `net_constructor.py` (needs torch).
- Deploy diagnostic (oracle prior): `net_deploy_diagnostic.py` (torch-free).
- Amortized vs cold (learned prior): `net_amortized_vs_cold.py` (torch-free).
- Earlier toy stages (preserved): the fixed maze and fixed CTF (`experiment.py`,
  `ctf_*.py`, etc.), which demonstrated the credit-assignment plateau.
