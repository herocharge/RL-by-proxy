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

The playbook is deterministic and known, so on a **successful** run the outcome
alone already recovers every per-host label: every exploit it chose landed, and
landing implies correct (the wrong exploit never works). Outcome-only supervision
also uses **failed** runs — but only as a weak label ("the chosen sequence failed
somewhere"). The trace's edge is a **lower-variance, better-localized failure
label**: on a failed run it confirms the chosen exploits up to the stopping host
as correct and pins the single suspect host.

So the claim is **not** "trace-supervised beats outcome-supervised." It is that
failure localization carries a measurable amount of per-execution information, and
the research question is **how much, and in which regime.** Because a well-trained
constructor fails rarely, that benefit is largest early in training and on hard
targets and **shrinks as the constructor improves** — that shrinkage is the
predicted *shape* of the effect, not its disappearance.

The localization is tight: the prefix is cleanly confirmed (landing ⇒ correct),
and the only residual ambiguity is the **single stopping host** — wrong exploit
vs. a correct exploit that misfired. That ambiguity is non-recoverable in
hindsight and is the one place reinforcement learning is actually required:
resolving it means spending detection budget to retry, versus re-planning around
the host. So the method is **trace-bootstrapped** — supervise the
hindsight-recoverable decisions (an auxiliary loss / learned baseline that cuts
policy-gradient variance), and reserve the policy gradient for the
non-recoverable residual and the retry-vs-re-plan budget decision. This answers
"why RL, not supervised learning" without needing a branching topology.

**What the step-2 signal check established (torch-free, `net_signal_check.py`).**
The trace advantage has two distinct parts, and they separate cleanly:
1. **Clean-prefix signal — carries the benefit.** The landed prefix of a *failed*
   run gives confirmed per-host labels the outcome cannot attribute. Its find-cost
   advantage scales with the **failure rate**: validated 2×→120× as chain length
   2→6 (reliability 1.0), and 6×→51× as reliability falls to 0.6 — both knobs
   raise the failure rate. It collapses to ~0 once the learner masters `g`.
2. **Stop-host label (the suspect) — the RL residual.** Clean only at reliability
   ≈ 1.0 and **~99% ambiguous below** (a correct exploit that misfired is
   indistinguishable from a wrong one), so it is reserved for RL, not supervision.

So the failure rate is the robust primary driver (moved by both chain length and
low reliability); reliability *additionally* governs whether the suspect is usable
at all. This is exactly the trace-bootstrapped split, now validated.

## Environment (`net_g.py`, `net_env.py`)

A **target** is a linear chain of hosts. Each host exposes a **d-bit fingerprint**
(d ≈ 8, so 2^d possible fingerprints — its version/config). The exploit that works
on a host is `g(fingerprint)`, a function **fixed across the whole distribution**
that the constructor must learn. Boot-to-root: for each host, `scan`, land the
`g`-correct `exploit`, `advance` (a shell grants reachability to the next host, so
every host must be exploited), and `escalate` the final host for the flag.

**`g` and its structure knob (load-bearing, pinned here).** `g` maps a fingerprint
to one of a small set of exploits via code bits that are parities of `order`
fingerprint bits. `order` is the x-axis of "how much structure":
- low `order` → `g` is smooth / low-dimensional; nearest-neighbor or a linear
  probe learns it and generalizes, so a learned constructor is **unnecessary**;
- high `order` (parity-like) → local methods fail and a learned `g` is justified.
The NN / enumerate-consistent-with-recon honesty checks are interpretable *only*
relative to this declared `order`. (Validated: 1-NN held-out accuracy ≈ 0.76 at
`order` 1 and ≈ 0 — worse than chance — at `order` ≥ 4.) The constructor learns
`g_θ` and applies it to the recon'd fingerprints to choose the per-host exploits;
the playbook is that per-host exploit **plan** plus the fixed
scan/advance/escalate skeleton (a straight-line plan, not a decision list).

**Stochastic execution** (keep): the correct exploit lands only with probability
`reliability`; a non-landing host stops the run. The scarce resource is the
**real-execution budget** — each deployment is one noisy run — and resolving the
stop-host ambiguity means spending real executions to retry. `reliability` creates
the stop-host ambiguity; **chain length** is the independent difficulty knob (it
moves the failure rate without touching ambiguity).

**Reconnaissance** `recon(target, coverage)` reveals the host fingerprints (not
`g`), available to every method so the comparison isolates amortization from recon
access.

## Research questions

- **RQ1 — magnitude and regime of the localization benefit (not a bare win).**
  How large is the reduction in **find-cost** (real executions until the method
  holds a target-solving playbook) from trace-supervised vs. outcome-supervised
  construction, and in which regime (failure rate, difficulty) does it matter?
  Against recon-fair per-instance Bayesian optimization, with NN /
  enumerate-consistent-with-recon as honesty checks.
- **RQ2 — the interaction (validated shape in the signal check).** The
  clean-prefix benefit **tracks the failure rate** (training stage, chain length,
  low reliability) and **collapses as the constructor masters `g`**. Separately,
  the **reliability** axis governs whether the stop-host label is usable at all
  (clean at ≈1.0, ambiguous below) — the boundary between what trace-supervision
  recovers and what RL must resolve.

**Metric — decomposed, not bundled.** Split real executions into **find-cost**
(executions until the method holds a playbook with true success-prob ≥ τ) and
**verify-cost** (executions to certify ≥ τ at confidence 1−δ). The localization
effect lives in **find-cost**; verify-cost is paid equally by both arms and is
reported separately so it does not dilute the effect. Cap the per-target budget
and report **censored** — boundary targets whose true prob ≈ τ have diverging
verify-cost and must not dominate. Primary metric: find-cost, stratified by
difficulty and reliability, with CIs.

**Baselines.** Outcome-supervised amortized; recon-fair per-instance BO;
nearest-neighbor / enumerate-consistent-with-recon (interpreted relative to `g`'s
declared `order`).

## Scope — in, and explicitly deferred

In scope: RQ1, the failure-rate / reliability interaction, the trace-bootstrapped
method, and the baselines, on the linear-chain environment with iid train/test
targets (honestly: this tests interpolation to unseen fingerprints, not
distribution shift).

Deferred to future work (do **not** build for this paper): distribution-shift /
extrapolation holdouts; branching topology (where "chaining" and richer structural
traces become real); a full hybrid method beyond trace-bootstrapping; a
scalar-vs-trace surrogate framing; a 2×2 design as a headline. One claim, the
baselines to keep it honest, nothing wider.

## Build plan

1. **Env finalize** — DONE. Fingerprints + a pinned `g` with an `order` structure
   knob (`net_g.py`), plan-based stochastic simulator (`net_env.py`). Validated: at
   low `order` 1-NN learns `g` and generalizes (≈0.76), at high `order` it fails
   (≈0, worse than chance); oracle is stochastic (know ≠ win); chain length moves
   failure rate independently of reliability.
2. **Signal check (critical de-risk) — DONE, PASSED (`net_signal_check.py`).** A
   GF(2) learner whose class matches `g` isolates label-efficiency from
   learnability. Result fires on the interaction: the clean-prefix trace find-cost
   advantage scales with failure rate (2×→120× over chain length 2→6; 6×→51× as
   reliability 1.0→0.6), collapses as the learner masters `g`, and the stop-host
   suspect is clean only at reliability 1.0 (~99% ambiguous below). The kill-switch
   did not fire; the core claim's shape holds.
3. **Trace-bootstrapped constructor + outcome-only twin** — policy-gradient
   constructor; the auxiliary trace loss is the *only* difference between arms.
   Dense shaped reward, learned baseline, fixed rollouts-per-reward.
4. **Baselines** — recon-fair BO; NN / enumerate.
5. **Experiment** — RQ1 (find-cost; verify-cost reported separately) + the
   interaction; stratified, with CIs, budget-capped and censored.
6. **Write-up** — six pages, one claim.

## Status

Done and tested (torch-free): Build-plan step 1 — the fingerprint + pinned-`g`
structure (`net_g.py`), the plan-based stochastic simulator with recon
(`net_env.py`), and the structure-knob / knob-dissociation validation
(`tests/test_net.py`). `net_dsl.py` (the old decision-list representation) is
superseded by the plan representation and kept only for the legacy CTF/maze files.
Build-plan step 2 (signal check, `net_signal_check.py`) is DONE and the de-risk
passed — the trace advantage fires on the interaction (scales with failure rate,
collapses as competence rises; stop-host suspect ambiguous below reliability 1.0).
Not yet built: the constructor, the BO baseline, the experiment harness.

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
