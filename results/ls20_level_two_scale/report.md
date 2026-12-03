# Does a larger execution budget solve LS20 level 2?

We extended the six [two-level searches](../ls20_level_two/report.md) on optimizer seeds 0–9. Each seed searches the same fixed game independently. Each candidate is one complete DSL program that starts at the original reset, receives +1 when the game advances a level, and can take up to 100 movement actions in total. A solution earns two rewards in the same execution. An unsuccessful seed stays in the denominator at every budget.

## Did any program clear both levels?

**No. All six methods solved 0/10 seeds at 8,192 executions per seed.** The extension ran 368,640 new programs, bringing the cumulative total to 491,520 real executions. The searches reached the second board 484 times and issued 21,243 actions there. Four programs crossed onto it on their final instruction. For any single method, 0/10 gives a two-sided 95% Wilson interval of 0–27.8% over optimizer seeds at this cap on this fixed game.

| Cumulative executions per seed | Programs clearing level 1 | Actions on level 2 | Programs clearing level 2 |
|---:|---:|---:|---:|
| 2,048 | 96 | 4,430 | 0 |
| 4,096 | 245 | 11,487 | 0 |
| 6,144 | 378 | 16,998 | 0 |
| 8,192 | 484 | 21,243 | 0 |

| Method at 8,192 | Seeds reaching level 2 | Programs reaching level 2 | Actions on level 2 |
|---|---:|---:|---:|
| A2C, actual reward only | 0/10 | 0 | 0 |
| Generator trained on predicted reward alone | 0/10 | 0 | 0 |
| Frozen generator, duration and reward | 7/10 | 12 | 586 |
| Learned generator, duration and reward | 10/10 | 154 | 5,295 |
| Learned generator, disagreement and reward, two-step memory | 10/10 | 38 | 2,006 |
| Learned generator, disagreement and reward, four-step memory | 10/10 | 280 | 13,356 |

**Extra executions bought more attempts on the second board.** The strongest method for reaching it was again disagreement with four-step memory. It made it there in every seed, yet only 280 of its 81,920 programs did so (0.34%). Across methods, the three successive budget increases added 149, 133 and 106 entries. The 480 programs that issued a move on the second board produced 477 distinct action sequences when counted separately within each search. Different action sequences can still visit the same squares. [Checkpoint comparisons](comparison.csv) · [Per-seed measurements](per_seed.csv)

**The world model still struggled to anticipate the first reward.** Of 484 actual first jumps, 414 came after the 25-action imagination horizon. The selected program was forecast to earn a positive reward within that horizon in 469 deployments. None of those 469 actually earned a reward in its first 25 actions. More real experience produced more exposure to level 2, while the reward forecasts remained a weak basis for choosing programs. Among programs that reached level 2, 255 ended at 100 total actions. Finishing the task with a longer real action budget is a separate question.

The recorded searches used 21,345,270 real movement actions and the model-based methods simulated 6,553,600 candidate trajectories. All 60 previous histories matched in both continuation stages. No program qualified for a separate winner-verification execution. Per-seed elapsed seconds cover reconstruction and search in the two extension stages under concurrent local load. [Execution accounting](accounting.csv) · [Verified winners](verified_winners.json)

For a replay of the seed with the most entries, we separately ran its 39 level-1-clearing programs from reset and matched their complete traces to the archive. In four-step disagreement seed 4, execution 4,402 visited 16 different squares on level 2, the widest coverage among those 39. It earned +1 on action 27 and the game reported game over on action 93. This visualization check used 39 additional real executions and 3,555 movement actions outside the search totals. [Replay measurements](best_seed_replay.json)

## What was scaled

Each method received up to **8,192 real program executions per seed**, four times the original limit. We measured cumulative outcomes at 2,048, 4,096, 6,144 and 8,192. A successful seed stops at its first solution. A2C uses the actual return. The five world-model methods still imagine 16 candidate programs per real execution and can predict up to 25 actions for each. Their generator, transition tables, memory settings, reward and program language follow the original protocol.

The earlier experiment saved programs and full traces. To continue a seed, the runner reconstructs its generator, model, optimizer and random-number streams from initialization. It regenerates each previous candidate and checks its text before returning that execution's own saved trace to the training loop. At each extension the full reconstructed records, including model scores, choices and update counts where applicable, are checked against the archive. Every subsequent draw runs in the game from the original reset, including exact repeats. The learner applies the usual batch update when search continues past a boundary. The 4,096-execution checkpoint serves as the training history for the second extension. [Continuation code](../../synthesis_study/ls20/level_two_scale.py)

## Reading the measurements

An **entry** is one executed program that cleared level 1. An **action on level 2** is an action issued after the first +1, including a move that leaves the player in place. A program may enter the second level on its last instruction. We also count distinct nonempty sequences of actions taken on level 2 within each seed. That measures variety in issued moves and includes sequences that may lead to the same place. The game engine's second +1 determines success.

## Reproduction

Run from the repository root using the [pinned dependencies and game source](../ls20_fixed_level/report.md#reproduction), with the original corrected runs available under `results/ls20_level_two/runs`. We used one concurrent worker per seed and one PyTorch thread per worker. These commands are the sequential equivalents. The final check re-executes each winning program once from the original reset and records those validation executions separately.

```sh
py=/private/tmp/rl-proxy-ls20-venv/bin/python
game=/private/tmp/rl-proxy-ls20-download/ls20.py
grammar=/private/tmp/rl-proxy-karel-published
"$py" -m synthesis_study.ls20.level_two_scale --source "$game" --upstream "$grammar"
"$py" -m synthesis_study.ls20.level_two_scale_summary --source "$game" --upstream "$grammar"
"$py" -m unittest discover -s tests -p test_ls20_rewards.py
```
