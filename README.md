# RL by Proxy: Trace-Bootstrapped Amortized Construction of Exploit-Chaining Playbooks

We study **reinforcement learning by proxy**: a learner does not act in an
environment directly but *constructs* a small, deployable program (a "playbook")
that then runs autonomously and does the acting. Our setting is security, where a
playbook chains exploits to break into a target, you cannot run millions of trial
attacks against a live system, and you face many targets with each real attempt
expensive. The learner is trained in simulation and, given cheap reconnaissance
of a new target, produces a working playbook with few real attempts — reusing
what it learned across past targets instead of searching each one cold.

This is a simulated study. Real tools are modeled by their outcomes (an attack
graph), not invoked; a real-tool deployment demo against an isolated lab is a
separate stretch goal, not part of the core result.

## Thesis (the one claim this paper makes)

The playbook is a deterministic, known artifact, so a **successful** run already
implies every exploit it chose was correct — you recover all per-host positive
labels from the outcome alone, no trace needed. The execution trace adds
information **only on failure**: it is a *stopping-depth* observation that
confirms the exploits before the break and localizes the suspect to one host.

So the value of the trace is **failure localization**, and the trace advantage is
proportional to the **failure rate** — large early in training and on hard
targets, shrinking as the constructor improves. A second axis is
label-recoverability: when a failed exploit is ambiguous (wrong exploit vs. a
correct exploit that misfired, i.e. the low-reliability regime), the trace cannot
resolve it in hindsight; only spending detection budget to retry can. That
non-recoverable residual is where reinforcement learning is actually required.

**The method is trace-bootstrapped:** supervise the hindsight-recoverable
decisions (an auxiliary loss / learned baseline that cuts policy-gradient
variance) and reserve the policy gradient for the non-recoverable residual and
the budget-allocation (retry vs. re-plan) decision. This answers "why RL, not
supervised learning" without needing a branching topology.

## Environment (`net_env.py`, `net_dsl.py`)

A **target** is a linear chain of hosts, each running a service with an observable
**fingerprint**. The exploit that works on a host is `g(fingerprint)`, a
structured latent mapping shared across the distribution — so learning `g` is a
real generalization problem, not a small lookup. Boot-to-root objective: for each
host, `scan`, land the `g`-correct `exploit`, `advance` (a shell grants
reachability to the next host, so every host must be exploited), and `escalate`
the final host for the flag.

Execution is **stochastic and detectable**, so knowing the right exploit is
necessary but not sufficient: the correct exploit succeeds only with probability
`reliability`; the wrong exploit never works and is very noisy; noisy actions
accumulate detection and crossing the target's `defense` budget ends the run.
This is what creates the ambiguous (non-recoverable) residual.

**Reconnaissance** `recon(target, coverage)` reveals the host fingerprints (not
`g`), and is available to every method so the comparison isolates amortization
from recon access.

## Research questions

- **RQ1 (the claim).** Does trace-supervised amortized construction reach
  *certified success* on new targets with fewer **real executions** than
  outcome-supervised construction — and than recon-fair per-instance Bayesian
  optimization (with nearest-neighbor / enumerate-consistent-with-recon as
  honesty checks)?
- **RQ2 (the interaction, surprising either way).** The trace advantage tracks
  the **failure rate** (training stage, target difficulty) and narrows or inverts
  with **reliability** (ambiguous labels). The failure-rate axis is primary.

**Metric.** Real executions until **certified success**: executions until the
method certifies true success-probability ≥ τ at confidence 1−δ (verification
cost included, because a single run is noisy). Reported as distributions over
held-out targets with confidence intervals, stratified by difficulty.

**Baselines.** Outcome-supervised amortized; recon-fair per-instance BO;
nearest-neighbor / enumerate-consistent-with-recon.

## Scope — in, and explicitly deferred

In scope (this paper): RQ1, the failure-rate / reliability interaction, the
trace-bootstrapped method, and the baselines above, on the linear-chain
environment with iid train/test targets (honestly: this tests interpolation to
unseen fingerprints, not distribution shift).

Deferred to future work (do **not** build for this paper):

- Distribution-shift / extrapolation holdouts.
- Branching topology (where "chaining" and richer structural traces become real).
- A full hybrid method beyond trace-bootstrapping; a scalar-vs-trace surrogate
  framing; a 2×2 design as a headline.

The discipline rule: one claim, the baselines to keep it honest, nothing wider.

## Build plan

1. **Env finalize** — replace direct-σ recon with fingerprints + latent `g`; keep
   stochastic execution. Validate: `g` is learnable and generalizes to unseen
   fingerprints (a lookup/NN does not trivially match a learned `g`); diversity
   and the recon curve hold.
2. **Signal check (critical de-risk, before any RL)** — with a simple fixed
   learner, confirm hindsight failure labels speed up learning `g` over
   outcome-only, and that the gap tracks the failure rate. If this does not show,
   the claim is dead; find out first.
3. **Trace-bootstrapped constructor + outcome-only twin** — policy-gradient
   constructor; the auxiliary trace loss is the *only* difference between arms.
   Dense shaped reward, learned baseline, fixed rollouts-per-reward.
4. **Baselines** — recon-fair BO; NN / enumerate.
5. **Experiment** — RQ1 + the interaction; stratified, with CIs.
6. **Write-up** — six pages, one claim.

## Status

Done and tested (torch-free): the stochastic, service-typed, variable-size target
distribution with detection and recon (`net_env.py`, `net_dsl.py`,
`tests/test_net.py`). **Pending Build-plan step 1:** the fingerprint + latent-`g`
swap. Not yet built: the signal check, the constructor, the BO baseline, the
experiment harness.

## Running

```sh
python -m unittest discover -s tests          # all suites (ML deps required for the legacy maze suite)
```

The constructor and BO baseline will need `torch`; the environment, signal check,
and search/NN baselines are CPU/torch-free. Dependencies are in `requirements.txt`.

## Earlier stages (preserved for reference)

- **Fixed maze** (`experiment.py`, `environment.py`, `dsl.py`, `reinforce.py`,
  `baselines.py`, `results/`, `difficulty_analysis.py`, `validate_full_space.py`):
  random search vs. hill climbing vs. reward-only REINFORCE on an 8×8 maze; full
  enumeration and difficulty analysis.
- **Fixed CTF** (`ctf_env.py`, `ctf_dsl.py`, `ctf_reinforce.py`,
  `ctf_reinforce_trace.py`, `ctf_credit.py`): a single three-host boot-to-root
  network with an off-path decoy reproducing the maze's checkpoint-plateau
  credit-assignment trap, plus a trace-aware per-rule credit variant.

These share the decision-list DSL shape but use a single fixed task. The current
work generalizes to a distribution of stochastic targets and reframes the trace's
role as failure localization for an amortized constructor.
