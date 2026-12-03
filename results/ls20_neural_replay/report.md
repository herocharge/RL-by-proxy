# Does neural world-model replay help a program clear LS20 level 2?

**No setting produced a program that cleared level 2.** Each of the five seeds for each setting exhausted 4,096 real program executions. All 15 searches finished within the ten-minute limit. The execution count needed for a first solution remains unknown. [Per-seed executions and stopping reasons](per_seed.csv)

A follow-up reconstructed the forecasts for all 34 programs that reached level 2. Only one entered by action 25, and its model missed the level advance. [Trace analysis, action timelines and sampled programs](trace_diagnosis/report.md)

A subsequent experiment kept full-history replay and tested 50- and 100-action imagination against the 25-action control on the same seeds and execution budget. [Horizon comparison and forecast accuracy](../ls20_neural_horizons/report.md)

| World-model replay | Seeds clearing level 2 | Real executions per seed | Total real executions | Median seconds per seed |
|---|---:|---:|---:|---:|
| None | 0/5 | 4,096 | 20,480 | 279 |
| Full history | 0/5 | 4,096 | 20,480 | 262 |
| Recent 128 traces | 0/5 | 4,096 | 20,480 | 268 |

The comparison covers 61,440 real program executions. The two new replay settings used 40,960 of those. The remaining 20,480 were the matching no-replay controls already on record. All three methods reached the first level advance in at least one execution, so the best observed return was +1 in each setting. The game reported zero second advances. The data do not distinguish the methods on executions to a solution. With only five optimizer seeds per setting, the two-sided 95% Wilson interval for the probability of a clear by 4,096 is 0–43.4% for each setting. [Success by execution budget](success_by_budget.csv)

The audit checked all 61,440 recorded success flags against the actual level advances in their action traces. It also verified every replay draw and its eligibility window. In each seed, the two replay arms matched the archived control through the first eight decisions, before any replay could affect a proposal. They matched each other through decision 136, when the first replay draw with different eligible histories took place. No search produced a candidate requiring a separate verification execution. [Audit code](../../synthesis_study/ls20/neural_replay_summary.py) · [Verified solutions](verified_winners.json)

## Experimental setup

Every candidate was a complete DSL program, executed from the original fixed LS20 reset. The first official level advance counted as +1. A solution required two advances in the same execution. Every deployment counted once, including an empty trace, a repeated program, or a deployment interrupted by the clock. Search stopped at the first official solution, 4,096 real program executions, or 600 seconds per method and seed. There was no numerical cap on real actions within a program. Seeds 0–4 varied the search randomness and each search began with freshly initialized models.

The constructor used a 32-unit GRU and the same update from imagined scores in all three settings. There was no rewarded-program imitation. Each deployment ranked 16 candidates, each imagined for up to 25 actions, using predicted reward and disagreement among five neural transition predictors. Each predictor used a 64-unit hidden layer and received the same public inputs available in the previous experiment. After each deployment, a member included the new trace with probability 0.8 and took one Adam step on up to 64 transitions from an admitted nonempty trace. [Architecture, grammar and optimizer settings](../ls20_proposal_ablation/protocol.md)

| World-model replay setting | Additional training after every eighth real execution |
|---|---|
| None | No extra update |
| Full history | Uniformly draw one trace from all preceding executions of the same search |
| Recent history | Uniformly draw one trace from the preceding 128 executions of the same search, or all preceding executions if fewer are available |

The current execution was excluded from each replay draw. Replay used the same per-member admission probability and training rule as training on a new trace. Separate random streams determined replay draws, admission, and transition samples. A replay read saved observations and issued zero game calls. The two replay searches used their own evolving experience. The no-replay comparator used the five matching online neural-model archives from the previous study. Those archived programs and data were used only in the comparison. [No-replay archives](../ls20_proposal_ablation/runs/) · [New replay archives](runs/)

## Reproduction

From the repository root with the [pinned game and grammar](../ls20_proposal_ablation/protocol.md#reproduction), the replay searches used five single-threaded workers, one per seed. Each worker ran its two searches sequentially, alternating their order across seed numbers. The archived control ran previously under the same per-search limits. Wall times reflect concurrent local CPU load.

```sh
py=/private/tmp/rl-proxy-ls20-venv/bin/python
game=/private/tmp/rl-proxy-ls20-download/ls20.py
grammar=/private/tmp/rl-proxy-karel-published
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/rl-proxy-ls20-mpl
"$py" -m synthesis_study.ls20.proposal_ablation --source "$game" --upstream "$grammar" \
  --seeds 0 1 2 3 4 --cap 4096 --seconds 600 --workers 5 \
  --variants neural_full_replay neural_recent_replay --out results/ls20_neural_replay
"$py" -m synthesis_study.ls20.neural_replay_summary --source "$game" --upstream "$grammar"
```

To regenerate the no-replay controls in a separate directory, use the same search command with `--variants neural_model` and an unused output directory. Pass that directory to the summary with `--control-root`.
