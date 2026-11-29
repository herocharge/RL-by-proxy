# RL by Proxy: Amortized Construction of Exploit-Chaining Playbooks

We study **reinforcement learning by proxy**: instead of an agent acting in an
environment directly, a learner *constructs* a small program (a "playbook") that
then runs on its own and does the acting. This matters when you cannot practice
in the real environment — our motivating case is security, where you would build
a playbook that chains exploits to break into a system but cannot run millions of
trial attacks against a live target. We face *many* targets and each real attempt
is expensive, so the goal is to train a constructor (in simulation) that, given
cheap reconnaissance of a *new* target, produces a working playbook with very few
or zero real attempts — reusing what it learned across past targets instead of
searching each one from scratch. We compare this amortized constructor against
Bayesian optimization run fresh on every target, measured in **real executions
per new target**.

This is a simulated study. Real tools are modeled by their outcomes (an attack
graph), not invoked; a real-tool deployment demo against an isolated lab is a
stretch goal.

## Why RL and not just search

For a single fixed target, Bayesian optimization is the right tool — and is our
baseline. RL earns its place only in the **many-targets** regime: a learned,
recon-conditioned constructor *amortizes* search across targets and transfers a
shared model of how programs behave, so per-new-target cost drops toward zero,
whereas per-instance BO pays its full real-execution budget on every target. The
central, falsifiable claim: BO is competitive on any single target, but the
amortized constructor wins across the distribution, with the advantage capped by
how accurate the transferred model stays on few real runs.

## The environment (`net_env.py`, `net_dsl.py`)

A **target** is a linear chain of hosts, each running one of three services, plus
a hidden per-target permutation `sigma` mapping each service to the exploit that
can work on it (patch levels differ across targets). Boot-to-root objective: for
each host, `scan` it, land the `sigma`-correct `exploit`, `advance` (a shell
grants reachability to the next host, so every host must be exploited), and
`escalate` the final host to capture the flag. A playbook is a six-rule decision
list over local observations.

Execution is **stochastic and detectable**, so knowing the right exploit is
necessary but not sufficient:

- the correct exploit succeeds only with probability `reliability`; a failed
  attempt is noisy and retryable;
- the wrong exploit never works and is very noisy;
- noisy actions accumulate detection; crossing the target's `defense` budget gets
  you caught and ends the run.

Consequences (validated in `tests/test_net.py`): a single fixed playbook solves
only ~17% of targets (genuine program-level diversity); full reconnaissance gives
~0.79 zero-shot success, not a guaranteed win; and a single real execution is
noisy, so several are needed to tell whether a playbook works — which is what
makes the real-execution budget meaningful.

**Reconnaissance** `recon(target, coverage)` reveals each service's correct
exploit independently with probability `coverage` (the rest unknown). This is the
only per-target information the constructor conditions on, and it is the project's
central knob: zero-shot solvability rises monotonically from ~0.05 (blind) to
~0.79 (full recon).

## Methods

- **Amortized constructor** (planned, `net_reinforce.py`): a recon-conditioned
  autoregressive policy trained with REINFORCE across training targets in
  simulation; deployed on held-out targets zero-shot or with a few real runs.
- **Per-instance BO baseline** (planned, `net_bo.py`): surrogate + acquisition
  over the program space, run cold on each test target using real executions only.

## Research questions

1. Amortized constructor vs per-instance BO: real executions per new target.
2. How much does recon buy? Zero-shot success vs recon coverage.
3. (Stretch) Does a shared surrogate that predicts execution *traces* transfer to
   unseen targets with fewer real runs than one predicting only scalar outcomes?

## Status

Done and tested (torch-free):

- `net_dsl.py`, `net_env.py` — stochastic, service-typed, variable-size target
  distribution with per-target `sigma`, detection, and `recon`.
- `tests/test_net.py` — diversity, recon informativeness, stochasticity, lockout.

In progress: amortized constructor (`net_reinforce.py`), per-instance BO
(`net_bo.py`), experiment harness (`net_experiment.py`), plots, write-up.

## Running

```sh
python -m unittest discover -s tests          # all suites (maze, fixed CTF, network)
```

Planned, once the methods land:

```sh
python net_experiment.py --train-targets 200 --test-targets 50 --seeds 0..29
```

Python 3.10+ and the dependencies in `requirements.txt` are required (the search
baselines and environment are CPU/torch-free; the constructor and BO baseline
need `torch`).

## Earlier stages (preserved)

The project began as fixed-environment toys, kept for reference and for the
credit-assignment demonstration they produced:

- **Fixed maze** (`experiment.py`, `environment.py`, `dsl.py`, `reinforce.py`,
  `baselines.py`, `results/`): random search vs hill climbing vs reward-only
  REINFORCE on an 8×8 maze. Full enumeration and difficulty analysis in
  `validate_full_space.py` / `difficulty_analysis.py`.
- **Fixed CTF** (`ctf_env.py`, `ctf_dsl.py`, `ctf_reinforce.py`,
  `ctf_reinforce_trace.py`, `ctf_credit.py`): a single three-host boot-to-root
  network with an off-path decoy that reproduces the maze's checkpoint-plateau
  credit-assignment trap, plus a trace-aware per-rule credit variant.

These share the decision-list DSL shape with the current network environment but
use a single fixed task; the current work generalizes to a distribution of
stochastic targets.
