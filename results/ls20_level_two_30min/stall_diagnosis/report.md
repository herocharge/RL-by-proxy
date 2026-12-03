# Why did seed 4 stop reaching level 2?

Execution 11,958 was the last **selected** program to enter level 2. The constructor still proposed a program that could enter at execution **12,156**. Its model forecast went wrong before the level transition. Later, the constructor mostly offered programs that stopped after at most one action, and the model almost always gave all 16 alternatives the same score.

## What changed in the candidate pools?

Each row covers 4,000 consecutive selections from 64,000 proposed programs. Every program starts from the same reset. “Zero or one action” counts how the program behaves with the recorded game observations. A distinct opening counts the first three actions in order, including programs that stop earlier. All proposals could be classified on both of these measures. [Window totals and 1,000-execution breakdown](windows.csv)

| Executions | Actual level-2 entries | Proposals taking ≤1 action | Selected programs taking ≤1 action | Mean distinct openings among 16 | Pools where scores differed |
|---|---:|---:|---:|---:|---:|
| 7,959–11,958 | 25 | 4.0% | 0.8% | 11.47 | 3,545 / 4,000 |
| 11,959–15,958 | 0 | 24.9% | 22.4% | 10.19 | 1,005 / 4,000 |
| 26,689–30,688 | 0 | 80.2% | 81.1% | 6.04 | 15 / 4,000 |

The decline was gradual. For example, at decision 30,000, five candidates stopped without acting, nine stopped after one action, one took two actions, and one took six. All 16 scored zero. Each of the 16 outcomes can be recovered from the archive, and all stayed on level 1.

The scoring signal also changed for identical program text. There were 304 texts present in both the first and last windows above. Giving each text equal weight across the two windows, the fraction of proposals with any disagreement bonus fell from **15.31% to 0.036%**. The common texts account for 2,786 matched occurrences per window. This comparison controls for which texts were proposed, within the subset that appeared in both windows. [Matched-program counts and weights](same_program_scores.csv)

## One missed entry, action by action

At decision 12,156 an unselected candidate followed the same 23 actions and public observations from reset as a program in an earlier archive. The earlier program earned the official level-advance reward on action 23. The two programs have different source text. Under the deterministic reset their shared history establishes the unselected candidate would also have entered level 2.

The original model imagined 25 actions for that candidate. It first predicted a different observation after **action 10**. On **action 11** the program responded to that prediction by choosing a different action. The model predicted zero reward, and the five predictors supplied zero disagreement bonus throughout its imagined path. All 16 candidates scored zero, so selection was a seeded random tie-break. The deployed program got game over after 129 actions on level 1. The 25-action horizon was long enough to include the real reward in this case. [Candidate texts, scores, source trace and forecast check](skipped_entries.json)

At execution 11,958 itself, only the selected candidate earned a positive score. That score came entirely from disagreement. The model predicted zero reward in 25 steps and the real program entered on action 40. Across all **299,680** proposals after that execution, the model never forecast a level reward.

## How much can the archive establish?

Of the 299,680 later proposals, **281,521** demonstrably stayed on level 1, **one** demonstrably entered, and **18,158** (6.06%) have unknown outcomes. In **12,050 of 18,730** later pools, every available choice demonstrably stayed on level 1. Coverage is strongest in the final 4,000 pools, where 63,258 of 64,000 candidates are known failures and 742 remain unknown. The last actual execution was interrupted by the wall clock. Its recorded prefix contains no level advance, and its eventual outcome is included among the unknowns.

The constructor learned from score differences across its proposals. As those differences disappeared, the selector usually had to break ties and the constructor received little information about which constructions to favor. Entropy regularization and optimizer state could still change its parameters. This is consistent with a feedback loop between increasingly short proposals and an increasingly uninformative score. One training history cannot establish which change drove the other. It does establish a missed entry early in the drought and a shortage of viable proposals late in it.

## How the offline check works

We reconstructed the original batches from seed 4 and the saved optimizer scores. The chosen slot, deployed program text and update counter matched the archive at all 30,688 decisions. No new game executions were used. For each candidate, the DSL interpreter consumed only observations already recorded after the identical sequence of actions from reset. A level transition, a recorded game over, or the program ending supplies an outcome. If the candidate requested an unrecorded continuation, the outcome stayed unknown. The index uses up to 256 actions per trace and also recognizes identical texts with an already established outcome.

For an independent check of unselected programs, we also indexed the paths through the first reward in three earlier sets of fixed-reset LS20 traces. These added 1,141 distinct routes to the first reward. They were used only in this retrospective analysis. The model forecast at decision 12,156 was reconstructed separately from the traces available **before** that decision and checked against its saved score, predicted reward and imagined length. [Additional trace sources](additional_witnesses.csv)

From the repository root, using the environment and pinned grammar of the original run:

```sh
export MPLCONFIGDIR=/private/tmp/rl-proxy-ls20-mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=/private/tmp/rl-proxy-ls20-venv/bin/python
grammar=/private/tmp/rl-proxy-karel-published
dir=results/ls20_level_two_30min
summary="$dir/disagreement4_4_1800s.json"
pools=/private/tmp/ls20-long-seed4-original-pools-dec3.jsonl.gz
"$py" -m synthesis_study.ls20.archive_pools "$summary" "$pools" --upstream "$grammar"
"$py" -m synthesis_study.ls20.stall_diagnosis "$summary" "$pools" "$dir/stall_diagnosis" --upstream "$grammar"
```
