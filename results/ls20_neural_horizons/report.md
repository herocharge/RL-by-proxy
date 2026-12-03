# What changes when the LS20 constructor imagines further?

**The 100-action horizon put 18 of 23 observed first advances within forecast length, compared with 1 of 17 at horizon 25. The model missed every one of those advances.** This identifies a limitation of the current reward predictor even when it has enough steps to anticipate an event. The constructor also uses disagreement among predictors. An imperfect forecast could still help it choose which program to execute. The real outcome is available for only the selected candidate in each pool, so the quality of that ranking remains an open question. [Individual level advances](entries.csv)

The project objective is still to find one program that clears both levels in as few real executions as possible. All three horizons recorded zero clears across five seeds at 4,096 real executions per seed. For each horizon the two-sided 95% Wilson interval is 0–43.4% for the chance of solving by this budget on this fixed game. The result leaves all three horizons viable and gives no ranking by executions to a solution. Entries and time spent acting on level 2 measure opportunities to learn there. How close the programs came to solving that board remains unknown. [First-solution results by budget](success_by_budget.csv) · [Per-seed results](per_seed.csv)

| Imagined actions per candidate | Level-2 clears | Entries on seeds 0, 1, 2, 3, 4 | Real entries within the chosen forecast’s length | Of those, advances correctly forecast on that action | Total imagined actions |
|---:|---:|---|---:|---:|---:|
| 25 | 0/5 | 1, 6, 1, 5, 4 | 1 of 17 | 0 | 5,023,743 |
| 50 | 0/5 | 0, 8, 0, 1, 1 | 6 of 10 | 0 | 10,150,831 |
| 100 | 0/5 | 3, 12, 1, 7, 0 | 18 of 23 | 0 | 19,521,063 |

An entry is a program that earned the first +1. At horizon 100, the chosen forecasts extended past the real first reward far enough to overlap **815 of the 1,417 real actions on level 2**, counted by action number from reset. At horizons 25 and 50, the overlaps were 3/1,062 and 94/577. This is temporal coverage. Across all 983,040 candidates scored during search, the consensus model predicted zero positive rewards. The reward term therefore contributed zero to candidate ranking at all three horizons. Disagreement could still change the selection and constructor updates. [Individual level advances and forecast lengths](entries.csv)

**A direct example.** On seed 1, execution 501, the 50- and 100-action searches selected the exact same program. Both real runs advanced on action 27 and reached game over on action 93. The 50-action forecast missed the reward. The 100-action forecast also missed it and continued seven actions past the real game over. More steps gave the model the opportunity to score these events, and its forecast missed both. [Horizon-50 archive](h50/runs/neural_full_replay_1.jsonl.gz) · [Horizon-100 archive](h100/runs/neural_full_replay_1.jsonl.gz)

![Observation agreement and complete trace agreement as the forecast is extended](forecast_agreement.png)

The left panel extends each program and its own decision-time model from the 25-action search. The vertical line marks its original planning limit. On the right, each series uses that search’s own programs with at least 100 real actions. Dotted segments extend beyond the horizon actually used for selection. Across all three searches, none of those programs had a completely accurate imagined trace through step 50. Yet even in the 100-action search, 62.57% of observation masks and 98.37% of action IDs agreed over steps 76–100. Individual observations and scripted actions can match again after the simulated history has diverged. [Per-seed agreement](drift_per_seed.csv) · [Agreement by action block](drift_blocks.csv)

The comparison covers **61,440 real program executions**. The two longer horizons used 40,960 new executions and the archived control supplied 20,480. Reconstructing the forecasts consumed zero new game executions. No candidate qualified for a separate winner verification. Median search wall times were 262, 249 and 257 seconds at horizons 25, 50 and 100. They include real gameplay, which varies with the programs selected. The online count of imagined actions rose to 3.89 times the 25-action count at horizon 100. [Raw search costs](per_seed.csv) · [Verified solutions](verified_winners.json)

## Experimental design

Every program started from the same original LS20 reset. A solution required the same execution to earn both official level advances. The three searches used horizons of 25, 50 and 100 imagined actions per candidate, seeds 0–4, a 32-unit GRU constructor, 16 candidates per deployment and a five-member neural world model. Every eighth real execution, the world model trained again on a uniformly drawn earlier trace from the same search. The constructor learned from the imagined scores. Rewarded-program imitation was disabled. [Underlying online replay experiment](../ls20_neural_replay/report.md)

Every seed had up to 4,096 real deployments, with early stopping at the first solution. Repeated programs count as fresh executions. Real programs have no numerical action limit. The 25-action control uses the five archived full-history searches, all of which finished before their ten-minute deadline. The new searches have a one-hour wall-clock allowance per seed so each can spend the same real execution budget even when imagination costs more. Five single-threaded workers run independent seeds. No search receives another search's trajectories. Wall times reflect concurrent local CPU load.

## How drift is measured

For every deployed program we reconstruct the five predictors from their seed, training on prior traces and their original replay draws in order. Before training on the current program, we run it on its model's own predicted observations for up to 100 actions. The forecast through the original planning limit must reproduce the recorded length, predicted reward and disagreement-plus-reward score. Steps past the original limit are a retrospective calculation. They cannot affect training or candidate selection. This also lets us vary forecast length while holding the program and model fixed, since changing the online search horizon can change which programs get deployed.

- **Complete trace agreement through action (t)** requires the action ID, next observation mask and reward to agree at every step through (t).
- **Observation agreement at action (t)** compares the full 16-bit observation at that action. Forecasts can recover agreement after an earlier error. The block averages count matches across all real action slots in each consecutive block of 25.
- **One-step observation agreement** gives the decision-time model the actual current observation, action and preceding four observation/action pairs at that step. Comparing this with a forecast that feeds its own predictions back in helps diagnose the effect of losing track of the real history.

The main drift comparison uses the same programs within each search at each step: all deployments that issued at least 100 real actions. If an imagined program ends earlier, missing predictions count as misses. Shorter real deployments still count toward the solution budget, and the per-step files include an additional analysis using every real program that reached that particular step. A public observation describes which palette colors changed somewhere in the image. Several positions can produce identical masks. A correct mask alone cannot establish that the model tracked the game state.

## What changes when the same model imagines further?

The cleanest comparison uses the 12,549 deployments from the 25-action control that ran for at least 100 real actions. For each program, we kept its model at the instant the program was chosen. All 12,549 contribute to each row below. Only the first 25 imagined actions could have influenced the original decision.

| Action from reset | Whole trace correct through this action | Correct observation at this action | Correct observation given the real history |
|---:|---:|---:|---:|
| 5 | 42.06% | 71.19% | 73.40% |
| 25 | 4.23% | 67.64% | 78.50% |
| 50 | 0% | 64.05% | 73.57% |
| 100 | 0% | 67.41% | 77.13% |

At action 25, 531 programs still had a completely correct imagined trace. At actions 50 and 100 the count was zero. Individual observations could match again after a mismatch, and their accuracy fluctuated. Averaged over the four consecutive blocks of 25 actions, exact observation agreement was 70.33%, 62.00%, 67.40% and 61.43%. Action IDs agreed on 97.99% of real action slots in the last block. Executing a loop can therefore produce the right movements even after the model has lost track of their consequences. Giving it the real history recovered about ten percentage points of observation accuracy at action 100. [Pointwise agreement and denominators](drift.csv) · [Block averages and bit errors](drift_blocks.csv)

## Reproduction

Run from the repository root with the [pinned environment and grammar](../ls20_proposal_ablation/protocol.md#reproduction). The commands below reproduce the online search, all retrospective diagnostics and independent re-execution of any solution. Each diagnostic seed writes its complete counts into the diagnostics directory.

```sh
export MPLCONFIGDIR=/private/tmp/rl-proxy-ls20-mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=/private/tmp/rl-proxy-ls20-venv/bin/python
grammar=/private/tmp/rl-proxy-karel-published
game=/private/tmp/rl-proxy-ls20-download/ls20.py
for horizon in 50 100
do
  "$py" -m synthesis_study.ls20.proposal_ablation --source "$game" --upstream "$grammar" \
    --seeds 0 1 2 3 4 --cap 4096 --seconds 3600 --workers 5 --variants neural_full_replay \
    --horizon "$horizon" --out "results/ls20_neural_horizons/h$horizon"
done
"$py" -m synthesis_study.ls20.neural_horizons --upstream "$grammar" --workers 1
"$py" -m synthesis_study.ls20.neural_horizons --upstream "$grammar" --source "$game" --summarize
```
