# One program through two LS20 levels

Every execution starts at the same level-1 screen. A freshly sampled program can take up to 100 game actions in total. When the engine advances a level, that action earns +1. The same program continues at its current instruction, with its ordinary color-change sensors. The generator, optimizer and world model update between executions. Their usual update schedule and the program's control flow continue across the board change. The stopping condition is the first execution to earn both rewards, or 2,048 real executions. Ten optimizer seeds each start from scratch.

The constructor sees rewards through the learning algorithm and the world model trains on sensor/action traces. The level counter is used by the evaluator to compute the reward and the terminal success flag. All measurements of entry to level 2 below are derived afterwards from the first +1 in an executed program. A program can collect that reward on its final instruction, so we count programs that actually issued a subsequent action separately.

## What happened on the second board?

**No program completed level 2.** Each of the six methods used 2,048 real executions on each of ten seeds. Across 122,880 real program executions, 96 programs earned the first +1. Of these, 95 took another action. The programs took 4,430 actions on level 2 out of 5,788,101 real actions overall. Every method solved 0/10 seeds within this budget. The two-sided 95% Wilson interval for each individual method is 0–27.8% over optimizer seeds on this fixed task.

| Method | Seeds reaching level 2 | Programs reaching level 2 | Actions taken on level 2 | Seeds finishing level 2 |
|---|---:|---:|---:|---:|
| A2C, actual reward only | 0/10 | 0 | 0 | 0/10 |
| Generator trained on predicted reward only | 0/10 | 0 | 0 | 0/10 |
| Frozen generator, duration and reward | 2/10 | 3 | 96 | 0/10 |
| Learned generator, duration and reward | 10/10 | 24 | 823 | 0/10 |
| Learned generator, disagreement and reward, two-step memory | 7/10 | 20 | 1,077 | 0/10 |
| Learned generator, disagreement and reward, four-step memory | 10/10 | 49 | 2,434 | 0/10 |

The four-step model had the most experience on the second board. All ten seeds reached it, yet only 49 of the method's 20,480 complete programs reached it. A seed discovering one program that clears the first board does not make subsequent programs reliably clear it. A2C and the generator using only predicted game reward had no positive real training example. [Search totals](comparison.csv) · [Per-seed executions, returns and time](per_seed.csv)

## Could the model recognize the reward it had earned?

**The imagination horizon excluded most of the observed rewards.** Of 96 first jumps, 80 occurred after action 25. Even a perfect 25-step simulation from reset would end before those programs earned the reward. Across the five model-based methods, the selected program was predicted to earn a positive game reward on 60 deployments. None of those programs earned one on its real execution. Conversely, the selected candidate had zero predicted game reward on all 96 actual first jumps. It could still have scored well on duration or disagreement.

**Supplying the actual history only partly helped.** We reconstructed the decision-time models for the three learned generators using duration or disagreement. Together they observed 66 further reward events after their seed had previously earned a reward. For each of those events, we supplied the actual observations and actions up to the rewarding move, including when it occurred after action 25. The majority prediction assigned positive reward to 4 of 66 actions. At least one ensemble member predicted positive reward on 7. These are counts on known positive events, so they measure recognition of reward, not overall prediction accuracy. This check used zero additional real executions. [Per-seed conditional predictions](reward_prediction.csv) · [Offline diagnostic](../../synthesis_study/ls20/level_two_prediction.py)

Completing two levels calls for both discovering a first reward and retaining enough information to choose programs that can earn it again and continue. The measurements identify limited access to the second board and weak prediction of the first reward. They leave open how the same methods would perform with more data, a different dynamics model or longer imagination.

## What the world model remembers

The world model is an ensemble of five transition tables. Each table independently includes each whole real rollout with probability 0.8. For every included action it counts the observed outcome, a tuple of the next 16-bit color-change reading, scalar reward and termination flag. A lookup uses the current reading, proposed action and up to two or four earlier (reading, action) pairs in order. Each member uses the most frequent outcome at the longest matching history, falls back to progressively shorter histories, then to its action counts. For an entirely unseen action it predicts the current reading, zero reward and continued play. A majority or plurality vote over full outcome tuples drives the next imagined action.

There are two timescales here. The order of the last few moves supplies context within an execution. This window starts empty at the game reset and slides forward one action at a time, including across the first reward. The transition counts accumulate over the entire search for that seed. The recurrent neural network is a separate generator that chooses grammar productions while writing a program. Its hidden state describes the partially written program.

For example, in the original seed-0 level-1 archive, consider proposing an up move after two left moves with the same readings. Two particular four-step histories had identical last two (reading, action) pairs. In one history the new reading contained palette colors 3 and 11 on 14 of 14 occurrences. In the other it contained 3, 9, 11 and 12 on 12 of 12 occurrences. The extra two pairs let a predictor distinguish those recorded situations. The four-step window still has no explicit player position or board identity. [Transition table](../../synthesis_study/karel_model.py) · [Ensemble and imagined execution](../../synthesis_study/ls20/exploration_model.py)

## What the methods optimize

| Method | Signal used to train the generator or select a program |
|---|---|
| A2C | The sum of the real program's rewards trains the actor and critic. The success threshold is a return of 2. |
| Predicted reward alone | Rank and train on the sum of predicted game rewards across the imagined execution, using a four-step history. |
| Frozen generator, duration and reward | Rank by predicted reward plus imagined actions divided by 25. Keep the grammar distribution fixed. |
| Learned generator, duration and reward | Use that same score for selection and for the generator update. |
| Learned generator, disagreement and reward | Add predicted game reward to the discounted disagreement about future sensor readings. Test two- and four-step histories independently. |

The intrinsic scores use simulated duration or disagreement on normal observations. The sole external reward is +1 per level change. All five model-based arms score 16 imagined candidates per real deployment (eight sampled partial programs, two completions each) with a horizon of 25 actions. Selection is uniform for the first 16 deployments. The sampler and scoring settings thereafter follow the [level-1 comparison](../ls20_ablation/report.md). All trials use the same bounded DSL. The previous trials are separate experiments and supply no initialization or programs.

## Reproduction

Use the pinned engine and published grammar from the [original setup](../ls20_fixed_level/report.md#reproduction). The search command below is the sequential equivalent of ten concurrent workers, each running one seed with one PyTorch thread. Each repeated or zero-action program counts. The audit re-reads saved traces and uses zero game executions.

```sh
py=/private/tmp/rl-proxy-ls20-venv/bin/python
game=/private/tmp/rl-proxy-ls20-download/ls20.py
grammar=/private/tmp/rl-proxy-karel-published
"$py" -m synthesis_study.ls20.level_two --source "$game" --upstream "$grammar"
"$py" -m synthesis_study.ls20.level_two_summary
"$py" -m synthesis_study.ls20.level_two_prediction
"$py" -m unittest discover -s tests -p test_ls20_rewards.py
```

The earlier route-reuse pilot was stopped when the protocol was corrected. All its records are excluded from the results and accounting here. [Interrupted pilot accounting](../ls20_level_two_discontinued/README.md)
