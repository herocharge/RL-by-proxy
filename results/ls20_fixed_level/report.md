# Discovering a program for LS20 level 1

The question was how many complete programs each constructor had to run before one solved the same fixed game from the same starting screen. Each seed started search, policy weights and model counts from scratch. Every candidate, including an exact repeat or a program that took zero actions, received a fresh game instance and a full reset. All interaction ran locally. ARC Prize scores agents by their individual actions across levels. This study counts one execution per program and stops at the first level transition. [Official game source](https://arcprize.org/api/games/ls20-9607627b/source) · [ARC-AGI-3 benchmark](https://arcprize.org/arc-agi/3)

## What happened

**All seven methods solved 0 of 10 seeds.** Every run used its full budget. Across the comparison we recorded 35,840 actual program executions, 12,548 distinct program texts and 284,543 movement actions. The best return was 0 for every run. The success fraction by 100, 250, 500 or 512 executions was 0% for every method. At each cutoff the two-sided 95% Wilson interval for each method is 0–27.8%, reflecting the ten optimizer seeds on this single level. Executions to first solution beyond 512 are unknown. [Per-seed measurements](per_seed.csv) · [Candidate programs and traces](runs/)

| Method | Seeds solved | Actual executions | Movement actions | Median seconds per seed |
|---|---:|---:|---:|---:|
| Published hill climbing | 0/10 | 5,120 | 51,516 | 8.96 |
| Complete-program model + hill climbing | 0/10 | 5,120 | 51,516 | 9.16 |
| Partial-program model + hill climbing | 0/10 | 5,120 | 51,516 | 8.91 |
| Frozen generator | 0/10 | 5,120 | 37,336 | 5.30 |
| REINFORCE | 0/10 | 5,120 | 34,780 | 5.20 |
| A2C | 0/10 | 5,120 | 34,780 | 5.33 |
| PPO | 0/10 | 5,120 | 23,099 | 5.09 |

The median program took **one game action** for each method. The frozen generator sampled 1,389 programs that performed no actions, out of 5,120. For example, an initial conditional can skip its body because the screen has just been reset. Longer trajectories were possible. An independently verified program solved in 15 actions, as described below.

**The world model learned something about what an action would do.** We replayed the complete-program model's ten search histories from scratch. Before training on each new execution, we gave the model the actual observation history and action at each step. It predicted the exact set of changed colors correctly on 42,312 of 51,516 steps (82.1%), counting unknown transitions as misses. Simply predicting that the current sensor reading would repeat was correct on 35,614 steps (69.1%). This measures one-step prediction on the candidates actually tried, including repeated programs. Predicting an entire imagined trajectory or predicting task completion is a different test. [Diagnostic and consistency checks](../../synthesis_study/ls20/summarize.py)

**The constructor could not use those predictions to favor a candidate.** Its ranking score is the sum of predicted rewards. Every observed reward was zero, and an unknown transition also contributed zero. The complete-program model ran 4,600 imagined executions and the partial-program model ran 8,362. Neither reordered a single batch. Across all ten paired seeds, each tried exactly the same sequence of real programs as ordinary hill climbing. Before first success, this particular model and scoring rule have no way to assign a positive score to a candidate.

The policy-gradient methods also received only zeros. Their entropy bonus could change sampling, but the reward supplied no evidence that one program was better. REINFORCE and A2C sampled exactly the same 512 programs in the same order on each paired seed. The comparison establishes a failure to discover a solution at this budget. It gives no ranking of which method would solve first with more executions.

## What the program could do

LS20 supplies four actions and a 64-by-64 screen. We reused the Karel program grammar, with sequences, fixed-count repeats (0–19), conditional branches, negation and while loops. We replaced the Karel instructions with LS20's four movement actions. Each color has one Boolean condition. For example, `changedColor9` is true if at least one pixel gained or lost color 9 between the previous action's final screen and the current one's. All 16 conditions start false. Positions, objects, game rules and intermediate animation frames are absent from this representation. In particular, a program can detect a change involving blue pixels but cannot ask where those pixels are.

Each program may take up to 100 movement actions. A program finishes earlier if it ends, completes the level or reaches game over. A while loop that repeats without an intervening action terminates the execution. Programs earn 1 when the engine reports that it has completed at least one level and 0 otherwise. The constructors receive no distance or partial-credit reward. The adapter verifies the game file's SHA-256 on loading and checks the initial screen, available actions, game status and level count at every reset. [Environment adapter](../../synthesis_study/ls20/environment.py)

## Methods and budgets

We used the seven methods from the single-start Karel comparison, rotating their order by seed. Each received 512 actual program executions on seeds 0–9. We chose an equal execution budget to compare discovery efficiency. There was no wall-clock cutoff on search. Absolute times depend on the machine and on the concurrent seed workers.

| Method | How it chooses a program |
|---|---|
| Published hill climbing | Generates ten mutations, takes the first strict improvement and restarts if the neighborhood has none. |
| Hill climbing with the complete-program model | Uses its learned transition table to simulate each mutation and tries the one with the highest predicted return first. |
| Hill climbing with the partial-program model | Keeps the syntax and first half of the action bindings, samples two ways to fill the remaining actions and ranks mutations by their mean predicted return. It executes the original mutation. |
| Frozen generator | Samples grammar choices with fixed probabilities. This controls for the programs the grammar favors before learning. |
| REINFORCE | Updates a recurrent program generator using the completed program's return and a moving-average baseline. |
| A2C | Trains a value estimate for the partially written program and uses it to weight the generator's updates. |
| PPO | Uses the same generator and value estimate, with clipped policy updates and multiple passes through each batch. |

Both model-based methods use only earlier real traces from their own seed. The table predicts the next color-change observations, reward and termination from the current observation, action and up to two earlier observation/action pairs. An unseen transition ends the imagined rollout with zero additional reward. Tied predicted returns preserve the original order. The methods share the Karel settings of three warm-up executions, a four-second total allowance for ranking and a 100-action imagined horizon. The policy methods retain the previous batch size of 16, network, optimizer, entropy bonus and update rules. Both the action names and color predicates have uniform prior weights within their respective grammar choices. [Hill settings](../../synthesis_study/protocol.json) · [Policy settings](../../synthesis_study/policy_search/settings.json) · [Study runner](../../synthesis_study/ls20/study.py)

## Independent check that the DSL can solve the task

After fixing the protocol and launching the searches, we encoded a public replay's route in the study language. The program moves up four times, left three times, down once, up once, right three times and up three times. The engine registered level completion on action 15. The program occupies 26 tokens and fits the depth and sequence limits. We also checked that the learned generator assigns a nonzero initial probability to every construction choice along this program. These checks establish that the goal, success detector and language agree on at least one solution. Two separate validation executions ran the same program, and both succeeded. The comparison used neither execution for training, ranking or initialization. [Public replay](https://arcprize.org/replay/d5ad9777-6ff7-46df-a12f-03aa518f47c1) · [Validation result](positive_control.json)

## Reproduction

We used Python 3.14.2, arcengine 0.9.3, NumPy 2.4.0, PyTorch 2.9.1 on CPU and one PyTorch thread per worker. These commands assume the repository root as the working directory and a Python environment with those versions. The pinned upstream checkout also supplies the published hill climber and the grammar interpreter.

```sh
git clone https://github.com/lelis-research/prog_policies.git /private/tmp/rl-proxy-karel-published
git -C /private/tmp/rl-proxy-karel-published checkout 983905892c012a153330d805b8bff53a0f81a1c6
mkdir -p /private/tmp/rl-proxy-ls20-download
curl -fsSL https://arcprize.org/api/games/ls20-9607627b/source -o /private/tmp/rl-proxy-ls20-download/ls20.py
ls20_source=/private/tmp/rl-proxy-ls20-download/ls20.py
hc_source=/private/tmp/rl-proxy-karel-published
python -m synthesis_study.ls20.study --source "$ls20_source" --upstream "$hc_source" --seeds 0 3 6 9 &
python -m synthesis_study.ls20.study --source "$ls20_source" --upstream "$hc_source" --seeds 1 4 7 &
python -m synthesis_study.ls20.study --source "$ls20_source" --upstream "$hc_source" --seeds 2 5 8 &
wait
python -m synthesis_study.ls20.summarize
python -m synthesis_study.ls20.check --source "$ls20_source" --upstream "$hc_source"
```
