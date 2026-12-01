# Fixed CTF simulator

- `dsl.py`, `env.py`: program representation and deterministic, configurable chain simulator.
- `search.py`, `behavior.py`, `metrics.py`: search methods, observation behavior grouping, and evaluator-call accounting.
- `reinforce.py`, `reinforce_trace.py`, `credit.py`: Torch constructors and trace credit calculation.
- `validation.py`: feasibility reference and optional full-space census.
- `experiment.py`, `baseline_study.py`: command-line runners and study output.
- `scaling_study.py`, `plot_scaling.py`: equal-wall-time chain scaling study and figures.
- `reward_sparsity_study.py`, `plot_reward_sparsity.py`: deeper reward placement study and figures.
- `capped_study.py`, `plot_capped.py`, `frozen_reinforce_check.py`: evaluator-call-capped study and learning check.
- `world_model.py`, `model_planners.py`, `model_based_study.py`: observable-trace model and CEM, beam, UCT planners.
- `depth_cem_control.py`, `plot_model_based.py`: direct-depth control and model-based study figures.
- `evidence/`: a separate stateful benchmark with visible evidence, ordered
  prerequisites, alternate routes, and one shared two-condition-rule policy.
- `causal/`: a separate multi-branch benchmark with cross-host prerequisites,
  irreversible preparation, ambiguous feedback, and a shared decision-list DSL.

From the repository root, use `python -m ctf.experiment validate` or
`python -m ctf.baseline_study reproduce`. The four `ctf_*.py` files at the root
are small compatibility entry points for older imports and commands.

For longer chains, create `ChainSpec(num_hosts)` and pass it to `evaluate`.
`segments_for_hosts(num_hosts)` gives the number of nine-choice program blocks;
`random_program(rng, segments=...)` and `mutate` work with those blocks. A
one-block program can be reused across all hosts as a shared policy. The
scaling study uses one block per three hosts so the program grows with the
environment:

```sh
python -m ctf.scaling_study --seconds 3 --hosts 3 6 12 24 --seeds 0 1 2 3 4
python -m ctf.plot_scaling
```

See `results/ctf_scaling/report.md` for the measured comparison and plots.

For reward-placement comparisons, `ChainSpec` accepts `deep_reward_mode` as
`none`, `late`, `periodic`, or `dense`. The three non-`none` schedules distribute
the same total deeper-host reward across different checkpoints. Run
`python -m ctf.reward_sparsity_study` after the original scaling study; its
results and plots are in `results/ctf_reward_sparsity/`.

For an evaluator-call-only comparison with no wall-clock cutoff, run
`python -m ctf.capped_study`; see `results/ctf_call_capped/report.md` for the
settings, complete results, and the separate trace-cache diagnostic.

For an online trace-model comparison, run `python -m ctf.model_based_study`.
Its per-seed thinking-time pool is set by `--thinking-seconds`; the real
evaluator-call cap is set separately by `--calls`. See
`results/ctf_model_based/report.md` for the held-out comparison and controls.

The evidence-driven benchmark is independent of those completed studies. Run
`python -m ctf.evidence.validation` for a feasibility check, then see
`ctf/evidence/README.md` for the interface and mechanics.

The newer causal benchmark lives in `ctf/causal/`. See
`ctf/causal/README.md` for its exact observation and action interface,
feasibility validation, and nonlearned search calibration.
