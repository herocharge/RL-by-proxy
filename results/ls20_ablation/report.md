# What helped a program generator solve LS20?

Every search started with an empty training set on the same LS20 level, from the same square and screen. Its job was to find one program that the game accepted as finishing level 1. Running a program from reset counted as one real execution, even if it repeated an earlier program, took no actions, or produced a training example. Each run stopped at its first success or 2,048 real executions. Each method used optimizer seeds 0 through 9. The four original comparison methods retain their archived runs at this same budget.

## What the matching key means

The player already carries a symbol. The lower-left display shows its current 3×3 pattern, and the exit shows the required pattern. The left-room switch changes the carried pattern. The screen at reset shows these two patterns, with `#` and `.` standing for the two palette colors.

```text
Carried    Exit
###        ###
#..        ..#
#.#        #.#
```

The right-hand pattern is a quarter-turn clockwise from the left. To finish, the program must get the carried pattern into the required orientation and reach the exit while it still matches. The logging code can compare the two patches on the public screen for analysis. Programs only sense which of 16 palette colors changed after their last action. The world model trains on these readings, actions, rewards and termination. Coordinates and pattern matches are available only to the experiment logger. [Screen recorder](../../synthesis_study/ls20/scale.py) · [Game interface](../../synthesis_study/ls20/environment.py)

## How many executions did other techniques take?

The learned generator trained and ranked by disagreement found a first solution in **7 of 10 seeds**. Its successful searches took 744, 747, 783, 1,116, 1,521, 1,597 and 1,906 executions. All ten seeds count toward the time to reach 50% solved, which was **1,521 executions**. The three remaining seeds each used all 2,048 executions.

| Search method | Seeds solved by 2,048 | Execution at which five seeds had solved |
|---|---:|---:|
| Published hill climber | 0/10 | Beyond the cap |
| Hill climbing, rank complete programs by predicted reward | 0/10 | Beyond the cap |
| Hill climbing, rank partial programs by predicted reward | 0/10 | Beyond the cap |
| Frozen grammar sampler | 0/10 | Beyond the cap |
| REINFORCE with game reward | 0/10 | Beyond the cap |
| A2C with game reward | 0/10 | Beyond the cap |
| PPO with game reward | 0/10 | Beyond the cap |
| Frozen generator, choose randomly among candidates | 0/10 | Beyond the cap |
| Frozen generator, favor longer imagined runs | 2/10 | Beyond the cap |
| Frozen generator, favor disagreement | 1/10 | Beyond the cap |
| Learned generator, favor disagreement | 7/10 | 1,521 |

The seven direct comparisons used 143,360 real executions in total. Their first 35,840 executions across the 70 runs reproduced the original 512-execution records. The two model-based hill climbers predicted task reward. Every actual training reward was zero, so their models assigned tied reward scores and retained the original neighbor ordering. For methods that exhausted the budget, their eventual discovery time remains open. Across optimizer seeds, a two-sided 95% Wilson interval is 0–27.8% for 0/10 and 39.7–89.2% for 7/10. These intervals apply to search on this level. [All methods and budgets](comparison.csv) · [Per-seed executions, actions and elapsed seconds](per_seed.csv)

Each dot in the figure is a seed's first successful real execution. The right column counts all ten seeds, including those that reached the cap without a solution. Blue marks the original learned disagreement method.

![First real solution across seeds for the learning, capacity and imagination comparisons](first_solutions.png)

## What changed in the generator before the first win?

We turned off candidate ranking and executed 256 fresh draws from each generator for each seed. The two generators in a seed had the same starting weights. The trained one had received feedback from 512 executions, all unsuccessful.

| What the sampled programs actually did | Frozen generator | Trained on imagined disagreement |
|---|---:|---:|
| Contained a `REPEAT` statement | 606 / 2,560 (23.7%) | 913 / 2,560 (35.7%) |
| Stopped without taking any action | 737 (28.8%) | 518 (20.2%) |
| Took at least 15 actions | 216 (8.4%) | 368 (14.4%) |
| Distinct action sequences per 256 draws, mean across seeds | 67.0 | 93.5 |
| Produced the matching symbol | 6 | 14 |
| Entered the exit corridor with that symbol | 0 | 0 |
| Solved the level | 0 | 0 |

Training increased the number of distinct movement sequences, increased use of `REPEAT`, and reduced zero-action draws in every paired seed. The learned and frozen generators sampled about the same number of distinct *program texts* per seed (203.7 and 206.6). The difference was in what those programs did on the board. Key matches were rare, and only six of ten seeds had more of them under training. These probes establish a change in exploration before the first reward. The effect on the probability of an unranked full solution remains unresolved at this sample size. [Per-seed probes](generator_probe_summary.csv) · [Checkpoint reconstruction and sampling](../../synthesis_study/ls20/generator_probe.py)

### Does disagreement explain the advantage?

| Training score for the generator | Score used to select the real program | Solved by 2,048 | First execution with five seeds solved |
|---|---|---:|---:|
| Frozen | Disagreement | 1/10 | Beyond the cap |
| Disagreement attributed to a random candidate in the pool | Disagreement | 0/10 | Beyond the cap |
| Each candidate's own disagreement | Disagreement | 7/10 | 1,521 |
| Predicted duration | Disagreement | 9/10 | 787 |
| Frozen | Predicted duration | 2/10 | Beyond the cap |
| Predicted duration | Predicted duration | 10/10 | 982 |

Giving each proposal feedback about its own behavior mattered. Keeping the same disagreement selector and shuffling only the training credit lost all seven solves. But the specific signal the generator learned from could be much simpler. Under the same disagreement selector, learning from duration got half the seeds to a solution in 787 executions. Ranking and training on duration solved all ten, with the earliest success at execution 182 and the last at 1,865. At the original 512-execution cap only one of those ten had solved. The ranking at a single small budget would have missed that difference.

One plausible explanation is that this level requires multiple movements in a particular order, while many draws from the grammar barely move. By sampling more programs capable of sustained movement, the generator creates more chances to both operate the switch and reach the exit during the same real execution. The independent probes support the first part of that explanation. Resolving how much of the gain comes from better movement order at a fixed duration would require a different control. The duration-based methods here still use the world model to imagine conditional branches and estimate when a candidate stops.

## Did a larger world model predict better on the same data?

We fit each model to the original learned generator's first 512 real traces per seed. From the independent frozen draws we selected nonempty programs whose text was absent from those training traces, counting each text once per seed. All three settings saw exactly the same training and test data. Different texts can still produce identical movements. In the one-step test, each prediction starts with the actual recent sensor readings. In the five-step test, the program chooses its next action using the model's own predicted readings.

| World model | Stored contexts per seed, mean | Exact next reading, 17,717 actions | Exact first five actions and readings, 337 eligible programs |
|---|---:|---:|---:|
| Five predictors, two pairs of history | 5,131 | 16,079 (90.8%) | 198 (58.8%) |
| Ten predictors, two pairs of history | 10,285 | 16,095 (90.8%) | 198 (58.8%) |
| Five predictors, four pairs of history | 24,092 | 16,257 (91.8%) | 209 (62.0%) |

A context is one stored history/observation/action entry in one predictor, summed across predictors. Longer history improved five-step accuracy by about three percentage points on these draws. Doubling the predictor count changed 16 net one-step outcomes and left the five-step total the same. Search also uses disagreement between predictors, so these accuracy measurements alone cannot predict how many real executions it will need. [Per-seed model accuracy](model_accuracy.csv)

## How did capacity and imagination change real execution cost?

Every row trains and selects using disagreement. The third column gives the number of real executions by which five of ten seeds had solved. The final column measures executions actually spent, charging 2,048 for each unsuccessful seed. A method can reach five successes early and still use more executions overall if other seeds run to the cap.

| Setting | Solved | Executions to five solves | Mean executions spent per seed |
|---|---:|---:|---:|
| Original, five predictors, two previous steps, generator width 32 | 7/10 | 1,521 | 1,455.8 |
| Remember four previous observation/action pairs | 10/10 | 913 | 1,030.3 |
| Use ten world-model predictors | 9/10 | 754 | 1,095.0 |
| Double the generator width to 64 (7,103 → 19,551 network parameters) | 9/10 | 817 | 1,005.6 |
| Eight partial programs × four completions, 32 trajectories per real execution | 7/10 | 862 | 1,218.7 |
| Four partial programs × four completions, 16 trajectories per real execution | 9/10 | 1,028 | 1,147.3 |
| Follow one sampled predictor per candidate, 16 trajectories per real execution | 7/10 | 1,228 | 1,424.4 |
| Follow all five predictors per candidate, 80 trajectories per real execution | 8/10 | 940 | 1,178.2 |

Longer history was the only capacity increase to solve all ten seeds. It beat the original on seven paired seeds, and on the same training data it also forecast five steps more accurately. That makes memory of recent observations a plausible contributor on this partly observed task. Longer history also changes when two situations count as a repeat for the disagreement bonus. The contributions of better forecasts and a changed exploration signal remain open.

Giving each partial program four completions instead of two while keeping eight partial programs got five seeds to success earlier, but both settings finished with seven solves. Distributing the original 16 simulations over four groups of four solved nine seeds. Simulating five whole trajectories for each fixed candidate produced eight solves versus seven from one sampled trajectory. Five paths found a solution earlier on six seeds, later on three, and both settings exhausted the budget on one. These comparisons distinguish trying more *programs* from evaluating the same program under more *possible model trajectories*. Ten seeds across this many settings leave considerable uncertainty about the ordering. [Paired comparisons](paired.csv) · [Success curves and 95% intervals](comparison.csv)

## Which comparison answers which question?

- **How much would other program search methods take?** We reran the published hill climber, its two variants that rank neighbors by predicted task reward, the frozen grammar sampler, REINFORCE, A2C and PPO with the larger execution cap. They retain the original settings. The reward is zero until a program finishes the level. The world-model methods that favor disagreement can score differences in predicted color changes before that first reward.
- **Does assigning the right imagined score to a program matter?** The shuffled-score control still chooses which program to deploy by the correct disagreement scores. At training time only, it randomly permutes the 16 scores among those 16 programs. The number and distribution of scores, update rule, entropy bonus and computational budget stay the same within a decision. Later proposals and trajectories can change as the generators diverge. A second control learns and selects using predicted duration, scaled by the 25-action horizon for the generator update. This control tests how far a simpler exploration objective goes. After the independent probes showed that training increased the number of long runs, we added a comparison that trains the generator on the same duration score but still chooses programs to deploy by disagreement. This changes only the generator’s training target relative to the original.
- **What does the generator learn to propose?** We restored the original learned generator just after 512 real executions in each seed, with all game rewards still zero. Replay reproduced all 512 selected program texts and update counts and the first selection after the checkpoint. For each seed we drew 256 fresh individual programs from that generator and 256 from its frozen initialization. We used the same fresh sampling randomness per batch, ran every draw, and kept repeats. There was no candidate ranking, parameter update or early stop. The resulting 5,120 diagnostic real executions are accounted for separately.
- **What does increasing model size mean here?** The world model consists of tables of observed transitions. We tried 10 predictors instead of 5 while retaining identical bootstrap samples for the first five on identical input data. Separately, we gave each predictor access to four preceding observation/action pairs instead of two. A third change widened the recurrent program generator from 32 to 64 hidden units. Only the generator has neural network weights. To separate prediction quality from changes in the search data, we also trained the three world-model settings on identical archived traces and scored them on identical previously unexecuted program texts per seed.
- **What does more imagination buy?** The original generator draws eight partial programs, then draws two completions per partial program. Each pair shares its first three grammar choices. This gives 16 complete candidates to score for each real execution. We tried four alternatives for each of eight partial programs (32 candidates) and four alternatives for each of four partial programs (16 candidates). We also kept the same 16 candidates per decision and changed how each is simulated. The original uses the majority prediction among five models at every step, producing one deterministic trajectory. Repeating it would give the same result. We instead followed one sampled model for a whole trajectory, or simulated all five models separately and averaged their scores. The one-versus-five comparison isolates the number of trajectories under this rule.

For all disagreement methods, the proposal with the highest mean score across its completions supplies the group, and the highest-scoring completion within it is executed. The score accumulates predicted disagreement about the next sensor reading, discounted by 0.97, plus predicted task reward. A repeated observation/action/history contributes the bonus only once within a trajectory. For a shared grammar choice, the generator update compares the group's mean score to the other groups. For a later choice it compares the completion's score to its siblings' mean. The original two-sibling case reduces to a single difference. [Constructor](../../synthesis_study/ls20/exploration.py) · [Transition model](../../synthesis_study/ls20/exploration_model.py)

## Reproduction

The 70 fresh baseline searches used 143,360 real executions, the 100 new generator searches used 122,473, and the independent probes used 5,120, for **270,953 new real program executions**. The four archived settings contributed 40 previously completed searches. Reconstructing checkpoints, checking forecast scores and evaluating prediction accuracy from the saved traces required zero additional game executions. Every recorded search was checked against its success flag, action count and stopping condition. For the generator methods we also replayed the seeded selection rule and checked the imagination counts. The sampled forecast checks reconstruct each variant's seed-zero world model from prior traces and verify its saved scores and lengths.

The [original setup](../ls20_fixed_level/report.md#reproduction) pins the game source and the published program grammar. These commands are the sequential equivalents of the comparison, including the supplementary duration-training comparison. The online studies used five concurrent workers with seed pairs `0 5`, `1 6`, `2 7`, `3 8`, and `4 9`. Two workers handled the supplementary comparison, splitting even and odd seeds. The independent generator probe used one worker. Elapsed seconds in the run files include competition for CPU. Execution counts determine the ranking.

```sh
py=/private/tmp/rl-proxy-ls20-venv/bin/python
game=/private/tmp/rl-proxy-ls20-download/ls20.py
grammar=/private/tmp/rl-proxy-karel-published
"$py" -m synthesis_study.ls20.study --source "$game" --upstream "$grammar" --cap 2048 --out results/ls20_ablation/baselines
"$py" -m synthesis_study.ls20.ablation --source "$game" --upstream "$grammar"
"$py" -m synthesis_study.ls20.generator_probe --source "$game" --upstream "$grammar"
"$py" -m synthesis_study.ls20.ablation_summary --upstream "$grammar"
```

Each real program could take up to 100 actions. The disagreement and length studies allowed up to 25 imagined actions per trajectory, chose randomly for the first 16 deployments, then updated a learned generator after each eight deployments. Its embedding has width 16. Training used Adam with learning rate 0.001 and entropy weight 0.001. The initial settings were fixed before running the main comparison. The supplementary duration-training comparison used the same duration scaling and optimizer settings as the initial duration study. The two earlier hill-climbing variants retained their original four-second total allowance for model ranking per seed and a 100-action imagination horizon. The direct policy-gradient methods trained on batches of 16 real programs. [New settings](../../synthesis_study/ls20/ablation.py) · [Policy settings](../../synthesis_study/policy_search/settings.json) · [Hill-climbing settings](../../synthesis_study/protocol.json)
