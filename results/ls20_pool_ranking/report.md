# Does the LS20 world model pick better programs than random?

**On game reward, none of the three horizons showed an advantage.** We reconstructed 30 decisions sampled independently of their outcomes. Each had 16 proposed programs. Running all 480 programs revealed exactly one that cleared level 1. Every horizon passed it over. In the other 29 pools every program earned zero, so even a selector with perfect knowledge of the outcomes would have tied a random choice. A uniform random choice in each of these same pools had a 1-in-16 chance of finding the rewarding program and a 15-in-16 chance of missing it. This sample does little to distinguish selectors on sparse reward. [All candidate ranks and returns](candidates.csv)

## What changed on the one decision that mattered for reward?

At seed 1, decision 2,899, candidate 2 cleared level 1 on real action **128** and ran for 194 actions. Even its 100-action forecast stopped before that reward. Its rank among the 16 programs improved from **9th at 25** to **7th at 50** and **7th at 100**. All three horizons selected candidate 10, which ran for 131 actions and earned zero. Candidate numbers here are the original zero-based positions in the pool. [Programs, scores and rankings for seed 1](pools/seed_1.json) · [Real traces](executions/seed_1.jsonl.gz)

The selection rule explains part of the miss. The constructor draws two completions of each three-token prefix. It chooses the prefix with the highest average score across its two completions, then takes the higher-scoring completion from that pair. At horizons 50 and 100 the rewarding program had the **second-highest individual score**. Its sibling scored zero, which put their prefix fourth out of eight. Even selecting by the individual score alone would have missed the reward here. All 2,256 forecasts in this experiment predicted zero game reward. Differences in model score came entirely from disagreement about future observations. [Frozen rankings](pools/) · [Search selection rule](../../synthesis_study/ls20/exploration.py)

## Did disagreement select programs that explored more?

We counted how many distinct public transitions each program experienced that had never occurred in that seed’s previous real search executions. A transition includes the previous four observation/action pairs (or the available prefix), the current observation and action, and the next observation, reward and terminal flag. Each distinct transition counts once within the program. All 16 candidates are compared against the same prior history. A new transition is evidence of different observable experience. Its value for future learning or solving the level is unmeasured.

| Choice in each of the 30 sampled pools | Real level-1 clears, total | New transitions per execution | Real actions per execution | New transitions per 100 real actions |
|---|---:|---:|---:|---:|
| Uniform random, exact expectation | 0.0625 | 6.34 | 71.65 | 8.85 |
| 25 imagined actions | 0 | 7.53 | 94.67 | 7.96 |
| 50 imagined actions | 0 | 7.67 | 93.03 | 8.24 |
| 100 imagined actions | 0 | 8.00 | 94.90 | 8.43 |

**Per real execution, the 100-step choices produced 26% more new transitions than the random expectation.** These programs also ran longer, and random had the higher rate per 100 real actions. Counting only each program’s first 25 real actions (or its full trace if shorter) gave totals of 56, 65 and 70 new transitions at horizons 25, 50 and 100, versus a random expectation of 36. The sample is small. For whole traces the 100-step choice beat the random expectation in two of five seeds, and in 13 of 30 pools, with two ties. Its 240 total new transitions fall inside the central 95% range of **99–299** for independently picking a uniform random slot once in each of these particular pools. This range describes the random selector on fixed pools. [Totals](totals.csv) · [Per-seed results](per_seed.csv) · [Exact random reference ranges](random_reference.csv)

Going from 25 to 100 changed the selected program in **6 of 30** sampled pools. Going from 50 to 100 changed it in **2 of 30**. All these changes preserved the observed game return. This measures the effect of rescoring a fixed pool. Changing the horizon throughout online training can also change the constructor, future pools and the data available to the world model. [Choice agreement](choice_agreement.csv) · [Earlier online horizon comparison](../ls20_neural_horizons/report.md)

## What happens to the original successful choices?

We separately reconstructed **all 17 decisions where the original 25-step choice cleared level 1**. None overlapped the 30 sampled decisions. Re-executing their 272 candidates found 18 level-1 clears, including one additional rewarding slot among the 255 originally unselected alternatives. The original selector reproduced its 17/17 by construction. Horizons 50 and 100 made identical choices on all 17 pools. They kept the original choice in 11 and switched to a zero-return program in six. A random slot would have produced 1.125 clears in expectation across these pools. Selecting these decisions because the original choice earned reward makes them a test of whether a longer forecast *keeps* that choice. The 17/17 and 11/17 figures cannot establish a general advantage over random. [Separate pool results](per_pool.csv)

No candidate in either group cleared level 2. These traces establish which programs earned the first reward and which experiences were new. They give no measure of distance to a level-2 solution. Subsequent training on these outcomes would be a different experiment.

## Protocol and execution accounting

The source was the five full-history replay searches that originally trained and chose programs with a 25-action horizon, seeds 0–4 on the same LS20 reset. For the primary sample, a separate random generator seeded with `703022 + seed` picked two different decisions uniformly from each of three equal blocks, 17–1,376, 1,377–2,736 and 2,737–4,096 inclusive. The first 16 decisions were random warm-up. The secondary sample was fixed by the original archive before evaluating any alternatives.

For each sampled decision we regenerated the constructor’s 16 candidates. We reconstructed the five neural predictors using earlier real traces and the original replay draws. We then scored the same 16 programs with that decision’s frozen model at 25, 50 and 100 imagined actions, using identical tie ordering. The 25-step length, score and predicted reward matched the archive for all 752 candidate slots, as did all 47 original choices. All rankings were written to disk before any diagnostic execution. Each slot then ran once from the verified original game reset, without a numerical action cap. All 47 re-executed original choices reproduced their full real traces, success flags and stop reasons. Diagnostic traces never entered either model’s training or the history used to measure novelty.

| Work | Real program executions |
|---|---:|
| Original search, already recorded, five seeds × 4,096 | 20,480 |
| Reconstructing the pools and computing 2,256 forecasts | 0 |
| Evaluating the 30 sampled pools × 16 | 480 |
| Evaluating the 17 original-reward pools × 16 | 272 |
| **New diagnostic executions** | **752** |

The 752 executions comprise 47 repeats of the archived choices and 705 alternative slots. Repeated program texts count each time. They issued **64,134 real game actions**. The exact random comparison averages the 16 measured outcomes per decision and needs zero additional executions. It holds the learned constructor fixed, so it isolates the deployment decision. It does not estimate how an entire online search trained with random selection would evolve. [Execution counts](execution_counts.json) · [Raw diagnostic traces](executions/) · [Frozen candidate pools](pools/)

## Reproduction

Run from the repository root with the [pinned game and grammar](../ls20_proposal_ablation/protocol.md#reproduction). The preparation step uses three independent CPU workers. The evaluation step runs serially. It reuses diagnostic records already present in the output directory. For a fresh execution, pass the same new `--out` directory to all three commands.

```sh
export MPLCONFIGDIR=/private/tmp/rl-proxy-ls20-mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=/private/tmp/rl-proxy-ls20-venv/bin/python
grammar=/private/tmp/rl-proxy-karel-published
game=/private/tmp/rl-proxy-ls20-download/ls20.py
"$py" -m synthesis_study.ls20.pool_ranking prepare --upstream "$grammar" --workers 3
"$py" -m synthesis_study.ls20.pool_ranking evaluate --upstream "$grammar" --source "$game"
"$py" -m synthesis_study.ls20.pool_ranking_summary
```
