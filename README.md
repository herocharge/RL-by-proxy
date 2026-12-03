# RL by Proxy

The project asks how many real executions it takes to find the first successful program on **one fixed instance**. Every candidate starts from exactly the same state and faces the same goal. Each optimizer seed starts search from scratch. Trace-based credit assignment is one possible way to save executions. The archived Karel studies introduce a separate four-start success criterion.

[Single-instance staircase results](results/karel_single_staircase/report.md) · [Checkpoint report](reports/rl-by-proxy-checkpoint.md) · [Experiment record](EXPERIMENTS.md)

## Earlier cross-instance study

Amortized construction of exploit-chaining playbooks: a learner is trained in
simulation and, given cheap reconnaissance of a new target, constructs a
deployable playbook that chains exploits to reach an objective, reusing what it
learned across past targets instead of searching each one cold. Real executions
(deployments) are the scarce resource.

**Honest headline of the results** (full account in `results_summary.md`): on this
decomposable task — each host's correct exploit is a function of its own
fingerprint, with clean recoverable labels — observing the execution **trace**
(per-host failure localization) is the difference between learning the mapping and
not, and **amortization beats per-instance search**. But once the supervised
baseline is made fair and strong, **supervised learning + greedy search solve the
problem and reinforcement learning is unnecessary**. The project therefore reads as
a characterization of *when* amortized exploit-chaining construction is and isn't an
RL problem, plus two methodological lessons (baseline strength decides the result;
verify the regime before building the method). See `results_summary.md`.

> Note: a branching/stateful-MDP variant ("Option 2") was prototyped to create a
> genuinely sequential problem where RL would be necessary. The niche was real (a
> budget-aware optimal provably beat all fixed policies), but a learned policy
> plateaued far short of the optimal and only marginally beat the fixed baselines,
> so that variant was dropped. This README documents the decomposable project that
> stands.

## The environment (`net_g.py`, `net_env.py`)
- A **target** is a linear chain of hosts; each host has a `d`-bit **fingerprint**.
- The exploit that works on a host is `g(fingerprint)`, a mapping **fixed across the
  distribution** that must be learned (parity-based; its complexity is the `order` knob).
- Execution is **stochastic**: the correct exploit lands with probability
  `reliability`; a non-landing host stops the run, exposing the **stop depth**
  (failure localization). `recon` reveals fingerprint bits with probability `coverage`.

## Key results (reproducible; see `results_summary.md`)
- **Signal check** (`net_signal_check.py`): the trace's value is failure
  localization; the advantage scales with failure rate (up to ~120x) and collapses
  as competence rises.
- **Constructor** (`net_constructor.py`, needs torch): trace-supervision reaches the
  oracle ceiling while outcome-only stays at chance; a **strong supervised baseline
  beats RL 4-6x** and generalizes better.
- **Deploy diagnostic** (`net_deploy_diagnostic.py`): greedy is near-optimal given a
  prior; sophistication does not help.
- **Amortized vs cold** (`net_amortized_vs_cold.py`): a learned prior beats cold
  per-instance search up to ~7x, but only where recon is informative.

## Running
```sh
python -m unittest discover -s tests          # all suites (ML deps needed for the maze suite)
```
The environment, signal check, and search/NN baselines are CPU/torch-free; the
constructor needs `torch`. Dependencies are in `requirements.txt`.

## Repository
- [Sokoban proxy study](sokoban_proxy/README.md) — real-execution budgets, trace-trained world models, and program construction on Jumanji and Boxoban. [Results](results/sokoban_proxy/report.md).
- `net_g.py`, `net_env.py`, `net_dsl.py` — the environment and representation.
- `net_signal_check.py`, `net_constructor.py`, `net_deploy_diagnostic.py`,
  `net_amortized_vs_cold.py` — the experiments.
- `ctf/` — the earlier three-host boot-to-root task, now configurable as a
  longer deterministic chain. Its simulator, DSL,
  search methods, validation, and study runner live together there. Small root
  entry points preserve the earlier CTF commands and core imports. Study results
  are in `results/ctf_baseline_study/`. Run `python -m ctf.experiment validate`
  for a feasibility check. Run
  `python -m ctf.experiment run --budget 500 --seeds 0 1 2 3 4` for the
  committed three-method comparison. Validation is not run implicitly.
  `ctf.scaling_study` runs the seven baselines against longer chains with a
  per-run wall-time limit; see `results/ctf_scaling/report.md` for plots.
  `ctf.reward_sparsity_study` compares deeper checkpoint spacing at a fixed
  added reward total; see `results/ctf_reward_sparsity/report.md`.
  `ctf.capped_study` compares the methods under a 2,000-evaluator-call ceiling
  with no time limit; see `results/ctf_call_capped/report.md`.
  `ctf.model_based_study` tests an observable-trace world model with standard
  nonlearned planners and a per-seed thinking-time pool; see
  `results/ctf_model_based/report.md`.
  `ctf.evidence` is a separate deterministic benchmark with visible evidence,
  ordered prerequisites, alternative routes, and a compact shared DSL. See
  `ctf/evidence/README.md` and the exploratory search calibration in
  `results/ctf_evidence_pilot/report.md`. No surrogate comparison has been run.
  `ctf.causal` adds dependent branches at each level, persistent preparation,
  ambiguous failure feedback, and a shared stateless policy. See
  `ctf/causal/README.md` and `results/ctf_causal_pilot/` for its mechanics and
  initial nonlearned search calibration.
- `experiment.py`, `environment.py`, `dsl.py`, `reinforce.py`, `baselines.py`,
  `plot.py`, `validate_full_space.py`, `difficulty_analysis.py`, `results/` —
  the original fixed-maze baseline experiment.
- `results_summary.md` — the full, honest account of all results.
