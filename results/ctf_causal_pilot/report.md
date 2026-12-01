# Causal benchmark search calibration

The scenario is `ctf.causal` with one fixed hidden instance (`instance_seed=0`),
milestone rewards, and 4, 7, 13, or 25 hosts. Each optimizer seed begins from
scratch. The 31-choice structured grammar supplies the prerequisite workflow
but has to discover the source side, entry method, preparation, and escalation
choices through actual evaluator calls. Neither search method reads the hidden
instance or feasibility witness.

Each run has a cap of **500 evaluator calls**, with no search wall-time limit.
Sideways hill climbing restarts after 30 rejected proposals and accepts new
equal-return strategies. Both methods evaluate every proposal, including
repeats. Success uses the evaluator's explicit `success` flag. The table keeps
all ten optimizer seeds in the denominator and shows 95% Wilson intervals.

| Hosts | Random solved | Sideways hill solved | Median best level, random / hill | Median wall seconds, random / hill |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 10/10 (CI 0.72–1.00) | 9/10 (CI 0.60–0.98) | 1 / 1 | 0.07 / 0.06 |
| 7 | 1/10 (CI 0.02–0.40) | 9/10 (CI 0.60–0.98) | 1 / 2 | 0.60 / 0.21 |
| 13 | 0/10 (CI 0.00–0.28) | 7/10 (CI 0.40–0.89) | 1 / 4 | 1.12 / 0.76 |
| 25 | 0/10 (CI 0.00–0.28) | 1/10 (CI 0.02–0.40) | 1 / 6 | 2.38 / 2.21 |

The first level remains reachable by random search, while the full program
becomes much less likely as branches and levels accumulate. Sideways hill
climbing improves a shared policy incrementally and is much stronger at 7 and
13 hosts, but usually fails to finish the 25-host case within 500 evaluations.
The single 25-host hill success occurred at call 319. These results show a
scaling challenge for these two methods; they do not establish that a learned
constructor is needed or superior. Only one hidden instance and ten optimizer
seeds were used, and uncertainty is wide.

The exact command, from the repository root, was:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m ctf.causal.pilot \
  --levels 1 2 4 8 --instance-seeds 0 \
  --optimizer-seeds 0 1 2 3 4 5 6 7 8 9 \
  --modes milestones --methods random sideways_hill \
  --calls 500 --restart-after 30 --output results/ctf_causal_pilot
```

Exact settings are in `settings.json`, individual runs (including best return,
first success call, actual evaluator calls, and wall time) are in `per_seed.csv`,
and unrounded confidence intervals are in `summary.csv`. Feasibility was
checked separately with `python -m ctf.causal.validation`; its instance-specific
witness was not used for candidate selection.
