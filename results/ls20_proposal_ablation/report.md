# Did any constructor find a program that clears LS20 level 2?

**All seven methods cleared level 2 on 0/5 seeds. This comparison identified no winner on the project objective.** The task is to find one program that earns two official level advances in a single execution from the original fixed reset, using as few real program executions as possible. We compare the fraction of seeds that solve by the same execution budget. Each unsuccessful seed stays in the denominator and its time to first solution is known only to exceed the number of executions observed. A new seed changes the search randomness only. [Settings and commands](protocol.md) · [Per-seed outcomes](per_seed.csv)

## How much experience did each search collect on level 2?

An entry counts one execution that cleared level 1. It tells us how often a method could collect experience on the second board. It gives no measure of how close the program got to earning the second reward. The table uses 3,936 real executions per seed, the largest budget reached by all 35 searches. [Matched comparisons](comparison.csv) · [Execution checkpoints](checkpoints.csv)

| Change to the control | Level-2 entries on seeds 0, 1, 2, 3, 4 | Total entries | Distinct opening eight moves on level 2, summed over seeds |
|---|---|---:|---:|
| Control, 32-unit constructor GRU | 4, 10, 9, 16, 8 | 47 | 46 |
| 64-unit GRU | 12, 12, 18, 14, 7 | 63 | 57 |
| 128-unit GRU | 6, 26, 4, 4, 8 | 48 | 46 |
| Replay old traces into the world model | 15, 5, 11, 18, 14 | 63 | 61 |
| Imagine 32 candidates per execution, up from 16 | 6, 8, 14, 10, 9 | 47 | 44 |
| Train the constructor on rewarded programs | 40, 206, 50, 20, 64 | 380 | 231 |
| Replace the world-model tables with five neural predictors | 3, 1, 1, 0, 0 | 5 | 5 |

![Entries into level 2 and distinct opening moves, with one mark per seed](paired_search.png)

Widening the constructor increased its parameter count from 7,103 to 19,551 or 62,879. The 64-unit GRU produced more first-level clears than the control in three seeds and fewer in two. The 128-unit GRU finished almost level with the control in total entries. Doubling the imagined pool yielded exactly the same total entries as the control. Replacing the tables with five feedforward networks (38,170 world-model parameters in total) yielded five entries. These networks used the same four-step history and a short training schedule.

Random replay into the table improved entries on four seeds and hurt one. Across the complete replay searches, only four of the 2,560 uniformly sampled old executions had earned a reward. Random replay chiefly reweighted ordinary interactions. The held-out tests below examine the separate explanation that replay prevented forgetting.

**Why was imitation so effective at clearing level 1 again?** The constructor stored up to 16 distinct programs that had earned positive return. Alongside its usual update from imagined candidate scores, it increased the likelihood of the grammar choices in up to four stored programs per update. Every positive example in this study earned exactly +1. That made clearing the first board the criterion for inclusion. Moreover, the update reinforced every grammar choice in those programs, including choices that governed play after the first reward. The 380 entries show that this training objective did what it encouraged. They provide no evidence that the constructor learned to finish the second board. This historical ablation adapted priority queue training. [Implementation and hyperparameters](protocol.md) · [Abolafia et al.](https://arxiv.org/abs/1801.03526)

Before each seed's first reward, this training has no examples. The two methods made identical selections through that first success on level 1, at executions 1,349, 1,235, 1,290, 1,084 and 1,875. In the following 512 executions they made 16 additional entries with imitation and six with the control. The larger difference emerged later. At 3,936 executions, the 380 entries represented 379 distinct program texts and 375 distinct complete action sequences on level 2, counted within seed. Counting only the first eight moves reduced that to 231. A different action sequence can still visit the same places. Of the 380 entries, 375 ended because the game reported game over. [After the first reward](after_first_reward.csv) · [Per-seed outcomes](per_seed.csv)

On seed 1, 108 of the imitation arm's entries earned their first reward within the 25-action imagination horizon. The selected program was correctly forecast to earn reward on 63 of those executions. All 63 correct positive forecasts for this arm came from that seed. The control had four entries within the horizon across all seeds and correctly predicted one. Training on rewarded programs can change which behaviors the world model sees and which rewards fall within reach of its forecasts. This comparison changes both, so it cannot assign the whole gain to better predictions. [Predictions and observed entries by checkpoint](checkpoints.csv)

## Did imitation change the chance of clearing level 1 on an unranked draw?

We froze the two constructors after execution 3,072 and switched ranking off. For each seed, we sampled 512 complete programs directly from each constructor. Every draw ran in the game from reset. No draw updated either constructor. This asks what would happen if we simply ran the *next proposal*, without letting the world model choose among alternatives. [Unranked test](protocol.md) · [Per-seed measurements](unranked_probes.csv)

| Frozen constructor | Entries on seeds 0, 1, 2, 3, 4 | Entries / executions | Cleared level 2 |
|---|---|---:|---:|
| Control | 0, 1, 0, 1, 2 | 4 / 2,560 (0.16%) | 0 |
| Trained on rewarded programs | 8, 15, 3, 7, 16 | 49 / 2,560 (1.91%) | 0 |

The probability of a first-level clear increased on every seed. All 49 entries from the imitation constructor had program text it had never executed during training. In every case the exact action sequence from reset to the first reward was also new to that seed. Many routes can still share useful subsequences, and different move sequences can reach the same squares. Both constructors produced zero second-level clears in this test. [Archived diagnostic executions](probes/)

## What does “recombining experience” mean here?

The constructor is a GRU that writes a program one grammar choice at a time. The world model is a separate learner that predicts what that program would observe if it ran. In the control, each of five tables looks up the current observation, the proposed action, and up to four preceding observation/action pairs. It can fall back to a shorter history. A program can therefore take a long sequence of actions that has never occurred from reset while still passing through many situations the tables recognize.

We checked the first actual program to reach level 2 in each control seed. In seed 1, its first reward came at action 121. The longest prefix it shared with **any** earlier execution from reset was four actions. Yet 100 of its first 121 local inputs had appeared somewhere in earlier executions. Across all five discoveries, 287 of 389 inputs were familiar, and the longest shared starting prefix ranged from 4 to 17 actions. All five programs were forecast to earn zero reward in the 25 imagined actions. Every actual first reward came later, at actions 30–121. This shows the search can produce new paths through familiar local situations. It still leaves open whether remembered transitions caused the useful choices or whether the generator happened to sample them while exploring. [First entry by seed](first_entry_evidence.csv)

## Should the world model rehearse earlier traces?

We reserved entire program texts from each seed's control history, trained all models on the same remaining traces in order, and repeatedly tested them on the same early held-out traces. An error means at least one of the 16 bits describing the next screen change was wrong. The model receives the true preceding observations for this one-step test. Long traces contribute more actions to the percentages. [Diagnostic design](protocol.md) · [Per-seed counts](retention_per_seed.csv)

| World model | Early set after 512 executions | Same early set after 4,096 | Late set after 4,096 |
|---|---:|---:|---:|
| Table | 4.37% | 2.27% | 11.69% |
| Table with historical replay | 4.41% | 2.34% | 11.85% |
| Neural predictor | 76.56% | 8.90% | 27.48% |
| Neural predictor with historical replay | 76.36% | 8.49% | 26.20% |
| Neural predictor with extra training on the current trace | 76.39% | 8.37% | 26.11% |

**Forgetting earlier situations had little support as the limiting factor.** The table's early-set error fell on every seed from the first to the final checkpoint. Its counts persist over the whole run. Replaying a trace increases the weight of experience already represented in those counts. For the neural predictor, replay improved on ordinary training, and one extra opportunity to train on the current trace at the same frequency did just as well on these two pooled measures. Other replay schedules and much longer training remain open. [All checkpoints and counts](retention_pooled.csv)

**How much was familiar?** Of the 39,468 held-out late actions, 36,958 (93.6%) used an exact local input that had appeared in training. On the other 2,510, the table made 10.56% errors using its fallbacks, the neural predictor made 33.51%, and simply predicting that the observation repeats made 61.35%. Even previously unseen windows can be predictable on this fixed board. The table also had important blind spots. Its error was 40/132 on level-2 actions, and it missed both actual rewards in the late set. The scarce level-2 examples limit conclusions about prediction there. [Errors by level and familiarity](retention_pooled.csv)

### Follow-up with a recent replay window

We repeated the fixed-trace analysis with one replay drawn uniformly from the preceding 128 eligible training traces after every eighth training trace. We chose 128 before inspecting this comparison and tested one window size. All models still trained on new traces as they arrived. Each seed used the same observations, test programs, bootstrap admission rules and replay frequency as in the corresponding full-history replay analysis. This follow-up consumed zero real game executions. [Settings](protocol.md) · [Recent-window results by seed, checkpoint and level](retention_recent_128/)

| Model at execution 4,096 | No replay | Full-history replay | Recent replay |
|---|---:|---:|---:|
| Table, errors on 39,468 held-out late actions | 11.69% | 11.85% | 11.77% |
| Neural predictor, errors on the same actions | 27.48% | 26.20% | 25.89% |
| Table, errors on the 132 level-2 actions in that set | 40 | 42 | 40 |
| Neural predictor, errors on those level-2 actions | 42 | 41 | 43 |

The neural model with recent replay made 121 fewer late-set errors than with full-history replay and had fewer errors in four of the five seeds. Giving the neural model an extra update on the current trace produced 26.11% error, close to both replay schedules. On the fixed early set, the two neural replay schedules both ended at 8.49% error. Recency gave a small improvement in pooled neural prediction accuracy. The small level-2 subset offers no evidence of better prediction there. A search using recent replay would have to run its own programs to measure its chance of finding a +2 solution.

## What would we try next?

Use the original constructor update from imagined candidate scores. Retire the rewarded-program imitation arm from the proposed method. The game still gives +1 after each official level advance. That observed reward remains available to train the world model. Its training examples are transitions from real executions, including the many actions that earn zero.

For replay, the environment stays fixed throughout a seed. What can change is the distribution of programs the constructor writes and the situations they visit. Sampling from recent experience can put more training weight on the situations the current constructor encounters. A short window can also contain no examples of a rare transition. In a count table, replay adds extra counts to selected transitions. Earlier counts are retained. The choice of replay window is an empirical question.

An online comparison would hold GRU width, imagination settings, replay frequency, seeds, and execution budgets fixed, varying only which earlier traces are eligible for replay. The scorecard is the fraction of seeds finding a +2 program by each execution budget and the real execution on which the first +2 occurred. If every seed stops before a solution, the comparison is inconclusive about which method solves faster.

The subsequent online study ran the neural world model with all three replay settings. Each finished with zero level-2 clears across five seeds at 4,096 executions per seed. [Online replay comparison](../ls20_neural_replay/report.md)

## Cost and reproducibility

The 35 searches used **143,200 real program executions** and 16,109,352 real game actions. Across their full budgets they entered level 2 on 706 executions and issued 44,531 actions there, just 0.28% of the real actions. They also scored 2,618,880 imagined programs taking 47,372,012 model steps. Frozen-constructor testing used **5,120 additional real executions** and 606,372 real actions. The held-out prediction analysis reused saved traces and incurred zero additional executions. No program qualified for a winner verification. The search protocol used seeds 0–4 independently for each arm. For any one arm, zero clears in five seeds gives a two-sided 95% Wilson interval of 0–43.4% for the probability of solving this fixed task under these limits. [All search runs](runs/) · [Per-seed costs, returns, and stopping reasons](per_seed.csv)

Thirty-four searches used all 4,096 executions. The imitation search on seed 1 reached the ten-minute deadline at execution 3,936. The median elapsed times per full run were 456 seconds for the control, 261 for GRU 64, 430 for GRU 128, 295 for table replay, 280 for the doubled pool, 368 for imitation, and 279 for the neural world model. Run times include real game actions, whose counts varied across methods, as well as construction, scoring and updates. Concurrent CPU load also varied. The common execution count keeps the main comparison interpretable. The seed-4 control exactly reproduced the first 4,096 programs, model scores and traces of the previous uncapped-action search. [Reproduction check](previous_control_check.json) · [Commands, versions, and settings](protocol.md)
