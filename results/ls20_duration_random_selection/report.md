# Does training on imagined durations help when the deployed program is chosen at random?

**Yes on this fixed level. Training on the 16 imagined durations and deploying one uniformly random candidate solved 9/10 seeds. Direct REINFORCE on actual duration solved 3/10.** The random-deployment method found its first clear earlier on nine paired seeds and spent 35.4% fewer real executions overall. Seed 7 was the exception. Direct REINFORCE cleared it at execution 1,877, while random deployment exhausted its 2,048 executions. [First clears for every seed](per_seed.csv)

| Training and deployment | Clears by 1,000 executions | Clears by 2,048 | Executions by which five seeds cleared | Mean executions spent per seed | Total real actions |
|---|---:|---:|---:|---:|---:|
| Train on actual duration, execute each sampled program | 0/10 | 3/10 | Beyond budget | 1,929.6 | 398,426 |
| Train on 16 imagined durations, deploy uniformly | 3/10 | 9/10 | 1,137 | 1,247.3 | 710,873 |
| Train on 16 imagined durations, deploy by predicted duration | 6/10 | 10/10 | 982 | 1,114.2 | 943,221 |

Means charge the full 2,048 executions whenever a seed exhausted its budget. All ten seeds contribute to each column. Fewer executions can still involve more individual game actions when the constructor proposes longer-running programs. [Totals and intermediate budgets](comparison.csv)

**Did ranking the 16 programs add anything?** Ranking cleared earlier on six seeds and random deployment cleared earlier on four. Ranking saved 1,331 real executions in total (10.7%) and cleared one additional seed. Seed 7 alone swung the comparison by 1,866 executions: the ranked method cleared at 182. The aggregate favored ranking, but its advantage varied substantially across the ten seeds. The larger improvement over direct REINFORCE persisted when the deployed program was chosen at random. This supports using imagined durations to train the constructor on this task. The direct baseline has a different training schedule and credit assignment, so this comparison cannot attribute the entire gain to the extra imagined examples alone.

Only random deployment was run anew. It used **12,473 new real executions** and 199,568 imagined program executions. The other two rows reused 19,296 and 11,142 archived real executions, respectively, for direct and ranked deployment. We verified every new selected slot against the seeded uniform permutation, all 16 forecast lengths per decision, the update counts, and every official success against its real trace. The first 16 deployments of each seed matched the ranked archive in program, trace, choice and forecasts. On the random-deployment histories, the original ranking rule would have chosen a different slot on 5,634 of the 12,313 post-warm-up decisions.

## What changed

The archived world-model search samples 16 programs from its current constructor. It estimates the duration of each by running it for up to 25 imagined actions, with a tabular world model trained on the real traces collected so far. The constructor samples eight three-token prefixes and two completions of each. When training, it compares each prefix’s mean score with those of the other prefixes, and each completion with its sibling. The training score for each candidate is its imagined duration divided by 25.

In the new runs, all 16 slots had an equal 1/16 chance of being deployed, independently of their forecasts. The constructor still used all 16 duration scores for its updates. At each decision we used the first slot of the original seeded random tie ordering. The original 16-decision warm-up, the 32-unit GRU, the five tabular predictors with two steps of history, and the update schedule in blocks of eight deployments were the same as in the ranked runs. Only the selected candidate ran on the real game, and its trace trained the world model. Each seed started with a fresh constructor and world model.

All three methods started every program from the same LS20 level-1 reset. Search stopped at the first official level clear or 2,048 real executions, with up to 100 real actions per execution. A repeated program or a program that took zero actions cost one execution. The two comparators use their archived runs. Direct REINFORCE executes the constructor's draws in sampling order and updates after batches of 16 real programs using their actual durations capped at 25. [Direct baseline and ranked comparator](../ls20_actual_duration/report.md) · [World-model training and selection](../../synthesis_study/ls20/exploration.py)

The ranked versus random deployment comparison changes one rule at the start of search. The new selection rule can then change the real traces collected, the model fitted to them, and the programs the constructor proposes later. The comparison with direct REINFORCE also changes how many training scores the constructor receives, how it assigns credit within a prefix, and how often it updates. The measured outcome is executions to first clear on this fixed level.

## Reproduction

Run from the repository root with the pinned game, grammar, and Python environment used for the archived runs. The first command group launches one new search per seed, up to four in parallel. The summary command checks saved traces and consumes zero real executions.

```sh
export MPLCONFIGDIR=/private/tmp/rl-proxy-ls20-mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=/private/tmp/rl-proxy-ls20-venv/bin/python
seq 0 9 | xargs -n 1 -P 4 "$py" -m synthesis_study.ls20.exploration \
  --methods learned_length_random_selection --cap 2048 --horizon 25 \
  --source /private/tmp/rl-proxy-ls20-download/ls20.py \
  --upstream /private/tmp/rl-proxy-karel-published \
  --out results/ls20_duration_random_selection --seeds
"$py" -m synthesis_study.ls20.duration_selection_summary
```

[Per-seed comparisons](per_seed.csv) · [Aggregate results at each budget](comparison.csv) · [New program and trace records](runs/) · [Verification code](../../synthesis_study/ls20/duration_selection_summary.py)
