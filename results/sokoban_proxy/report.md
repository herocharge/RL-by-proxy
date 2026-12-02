# Sokoban proxy construction under an execution budget

Every method had a cap of 100 actual program executions per board and optimizer seed, including repeats and learning. Methods stopped at the first actual success. There was no overall wall-time cutoff. All started from scratch on three fixed Jumanji boards. Optimizer seeds were 0–4. The first Boxoban training file supplied boards 0 and 1 by index, selected before observing results. Each real rollout lasted up to 120 primitive steps. Every search method used the same 120-instruction language. The world model and constructor ran outside the deployed program.

## Main comparison

Numbers in the last two columns are the median **most boxes simultaneously on targets** seen during any actual execution of a run. Solving requires all four. Every method, including the known-dynamics beam, solved 0/5 on each public board. On the calibration board, a dash means the seed used all 100 executions without solving.

| Method | Calibration solves | Calibration first success by seed (0–4) | Mean actual executions used on calibration | Boxoban 0 peak | Boxoban 1 peak |
| --- | ---: | --- | ---: | ---: | ---: |
| Uniform random | 1/5 | – / 14 / – / – / – | 82.8 | 2 | 2 |
| Distinct behaviors | 3/5 | – / 37 / 76 / – / 32 | 69.0 | 2 | 2 |
| Hill climbing | 0/5 | – / – / – / – / – | 100.0 | 1 | 1 |
| Sideways hill | 0/5 | – / – / – / – / – | 100.0 | 1 | 1 |
| Trace-cache hill | 0/5 | – / – / – / – / – | 100.0 | 1 | 2 |
| Direct CEM | 1/5 | – / – / – / – / 74 | 94.8 | 2 | 2 |
| Factorized REINFORCE | 2/5 | 52 / 12 / – / – / – | 72.8 | 2 | 2 |
| GRU REINFORCE | 0/5 | – / – / – / – / – | 100.0 | 2 | 2 |
| Exact transition memory + beam | 4/5 | 72 / 77 / 52 / 72 / – | 74.6 | 2 | 2 |
| Learned model + beam | 5/5 | 17 / 17 / 17 / 17 / 17 | 17.0 | 3 | 3 |
| Learned model + CEM | 5/5 | 17 / 17 / 17 / 17 / 17 | 17.0 | 2 | 2 |
| Learned model + UCT | 5/5 | 22 / 27 / 22 / 17 / 32 | 24.0 | 3 | 2 |
| Learned model + beam with learned proposal weights | 5/5 | 17 / 17 / 17 / 17 / 17 | 17.0 | 3 | 3 |
| Learned model + sampled actor | 0/5 | – / – / – / – / – | 100.0 | 2 | 2 |
| Known dynamics + beam (diagnostic) | 5/5 | 17 / 17 / 17 / 17 / 17 | 17.0 | 3 | 3 |

The main protocol used eight initial random executions and eight real executions for prospective comparisons. Execution 17 was the earliest model-selected program. The controls reused the same initial programs. The four-second imagination pool per seed limited computation; the model training and real deployments are included in wall time. A random completion scored by the model costs zero real executions, but its compute is recorded. These runs use the native shaped reward, so direct search also receives progress information.

## Exploratory ten-execution check

After seeing the main result, we removed the eight ranking executions and reduced the common random warm-up to two. The same two beam planners, boards and five seeds had at most ten real executions each. Execution 3 was the first possible guided deployment. This is an exploratory follow-up on the same layouts.

| Board | Exact memory first success by seed | Learned model first success by seed |
| --- | --- | --- |
| simple | – / – / – / – / – | 3 / 3 / 3 / 3 / 3 |
| boxoban0 | – / – / – / – / – | – / – / – / – / – |
| boxoban1 | – / – / – / – / – | – / – / – / – / – |

On the calibration board, the three actual executions included two full warm-ups and the successful deployment, for 250–260 actual primitive movements attempted per seed. Across seeds, the median run used 6,668 imagined completions, 356,572 predicted steps, and 0.18 seconds of planning.

## What the model learned

The local model correctly predicted 47,482 of 49,383 transition occurrences whose complete board and action had not appeared in an earlier execution of the same run (96.2%). Unknown predictions count as misses. Each whole trace was scored before training on it. On box pushes, it correctly predicted 8,251/8,326 observable outcomes. The model shares learned edits across translated and rotated two-cell neighborhoods. This is a strong assumption about locality, and the native goal and reward are known. It gives evidence of within-board generalization by this particular representation.

The prospective pairs changed one of the first 24 instructions and kept the remainder fixed. Only 6 of 60 pairs had different actual returns. The learned model ordered 6 of those correctly. This is a small comparison of completed programs with one shared suffix, not a precise estimate of credit for arbitrary partial programs. The same pairs were reused across model methods.

The warm-started learned beam reached three simultaneous targets in all ten runs on the public boards. Supplying exact dynamics to that planner also produced zero full solutions. This points to a limitation of the tested search and value estimates under their budgets. The fully sampled learned constructor did not improve on the beam planner. The action-only subset can express a different fixed path for each board, so these runs do not measure transfer of a deployed policy across layouts.

## Verification and accounting

The main study used **19,930 actual executions** across 225 independent runs; this includes the privileged beam diagnostic. The follow-up used **265** across 30 runs. The feasibility solver, isolated from search, used one additional Jumanji verification execution per board. Its successful programs took 10, 38, and 49 steps respectively. Total across both studies and the three verification executions: **20,198**. The search never used those programs. There were 7,124,264 model-scored completions in the main study, with cached prefixes counted in the separate model-step counter.

Per-seed files include actual executions, actual steps, first success, peak and final box counts, best return, wall time, imagination time, imagined completions, and predicted steps. The confidence intervals in the curve are 95% Wilson intervals over five optimizer seeds, conditional on each fixed board. For example 5/5 gives approximately 57–100%, and 0/5 gives 0–43%. Only two public levels were tested.

[Settings and exact commands](../../sokoban_proxy/README.md) · [Per-seed baselines](baselines.csv) · [Per-seed model methods](models.csv) · [Controls](controls.csv) · [Ten-execution check](early.csv) · [Success curves](success_curve.csv) · [Returns, calls and timing](summary.csv)

![Results of selected methods](comparison.png)
