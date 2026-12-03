# How many executions does it take to solve one fixed staircase?

Every candidate starts on the same 12×12 Karel board, at row 5, column 6, facing east. The goal marker is always at row 1, column 10, four rises away. Coordinates are zero-based. We chose this configuration before the rerun because it was the previously documented long climb. One execution runs one complete candidate from that exact reset. The first execution that reaches the marker ends the search. A new optimizer seed starts the method from scratch on the same instance.

The hill climber that scores partial programs with a trace-trained model had the lowest median, **249 executions**. Direct REINFORCE and A2C were close, at **257.5** each. All three solved all ten seeds. At 500 executions REINFORCE had found more solutions. At 1,000 the partial-program method had found more. This is a close comparison on one board.

| Method | Solved by 100 | By 250 | By 500 | By 1,000 | Within 10 seconds | Median executions to first success | Median seconds per run |
|---|---:|---:|---:|---:|---:|---:|---:|
| Published hill climbing | 1/10 | 4/10 | 8/10 | 9/10 | 9/10 | 294.5 | 1.963 |
| Hill + model scoring complete programs | 1/10 | 4/10 | 8/10 | 9/10 | 10/10 | 293 | 1.886 |
| Hill + model scoring partial programs | 1/10 | 5/10 | 8/10 | 10/10 | 10/10 | 249 | 1.915 |
| Frozen generator | 0/10 | 3/10 | 6/10 | 10/10 | 10/10 | 441 | 0.152 |
| REINFORCE | 0/10 | 5/10 | 9/10 | 9/10 | 10/10 | 257.5 | 0.118 |
| A2C | 0/10 | 5/10 | 8/10 | 9/10 | 10/10 | 257.5 | 0.122 |
| PPO | 0/10 | 5/10 | 8/10 | 8/10 | 8/10 | 294.5 | 0.239 |

The medians include all ten seeds. For example, plain hill climbing timed out once after 1,982 executions. Its eventual discovery count on that seed must exceed 1,982, which is enough to identify the two middle counts. PPO timed out twice, after 28,240 and 25,312 executions. These failures had best return zero. At the 2,000-execution threshold, the hill climber has nine known successes and one unknown outcome. The figure ends at 1,982 so that every seed contributes a known outcome throughout. The CSV gives the counts, unknowns and 95% Wilson intervals wherever the fraction is observed. [Discovery curves](discovery.pdf) · [Success by budget](success_by_budget.csv) · [All 70 runs](per_seed.csv)

## What did the model and the actor contribute?

### What does a solution look like?

A hand-written `repeat 4 { turnLeft move turnRight move }` reached the goal in 16 primitive actions. Each iteration takes one step north and one east and restores the starting heading. A second check using `repeat 3` ended one rise short and scored zero. These two verification executions came after the comparison and are separate from the search budget.

The hill climber with partial-program scoring sampled exactly that four-action body on seed 0 at execution 219, with a repeat count of 18. Karel terminated on reaching the marker during iteration four. PPO on seed 9 sampled the complete program `while noMarkersPresent { move turnRight }` at execution 365. In this configuration a blocked move turns the robot around in place, which allows this second loop to ascend as well. Across the 67 searches that succeeded, there were 45 distinct first-solution texts. None was the exact hand-written four-repeat program. [Saved candidates](runs/)

The frozen grammar yielded 179 successful draws out of 65,536. Using that measured rate for independent draws, the probability of at least one success by draw 250 is about 49.5%. This gives a scale for comparison with adaptive search. The reward gives no positive credit for a partial climb. Knowing a short solution exists and sampling one from this grammar are different tasks.

### Paired search results

The partial-program hill climber used fewer executions than the original on five paired seeds, more on three, and the same number on two. It samples completions of partially specified mutations and uses an observation-based model to order which candidates get a real run. That result is mixed evidence for the value of this way of using traces. No search method received a positive task reward before its first success. A legal but unfinished run scores zero, and leaving the stairs scores −1.

A2C beat its frozen generator on six seeds, tied on two, and took more executions on two. On seed 0, its first 280 candidates earned zero 241 times and −1 another 39 times. Candidate 281 reached the marker. The actor's 17 updates leading up to that sample therefore had information about failure and staying on the stairs. They had yet to observe a successful climb.

We also estimated the chance that a fresh sample from each A2C policy would solve **this exact board**. At the policy that produced the first solution, A2C averaged **2.729 successes per 1,000 draws**, versus **2.731** for the frozen generator. The estimated relative change was **−0.1%**, with a 95% interval of **−5.5% to +5.1%**. Earlier, after up to ten updates, the estimated change was +1.6% (−0.4% to +3.8%). One seed solved after seven updates and contributes its stopping policy to the early comparison. The earlier discovery counts are useful performance observations. This diagnostic provides little evidence that training consistently increased the probability of sampling a solution. [Probability estimates](solution_probability/summary.csv) · [Per-seed checks](solution_probability/per_seed.csv)

## How the comparison was run

- **Search.** We reran seven methods on optimizer seeds 0–9. Each method had ten seconds per seed, with no execution ceiling. Runs were sequential with method order rotated by seed. The search score, stop rule and learning labels all came from the one board. Every actual run counted, including identical programs and all training samples. The 70 searches used **79,457 real executions**, including 41,088 repeated program texts within their respective searches. The native evaluator checked the success condition. A reset check verified the initial board hash, robot pose, and goal on every call. The log audit checked that every program was charged once and that no search continued beyond its first success.
- **Methods.** The published hill climber and the two trace-model variants use the earlier mutation settings. Model methods retain their four-second allowance for imagined executions within the ten-second search time. The frozen generator, REINFORCE, A2C, and PPO use the earlier policy architectures, grammar restrictions, and optimizer settings. A full training batch of 16 candidates now costs 16 real executions. Each pair of policy-gradient methods and the frozen control produced identical first batches for the same seed. [Exact settings](settings.json) · [Source and single-instance runner](../../synthesis_study/fixed_staircase.py)
- **Probability check.** We reconstructed all 3,747 evaluated A2C samples from the new training returns and verified program-by-program agreement with the logs. The existing independent bank of 65,536 frozen draws already had exact labels for this single board: the old diagnostic tested the four-rise case first on every distinct program, and all 178 distinct programs that passed it also passed the remaining checks. We regenerated the draws, matched all 179 successful draw positions (including a repeat), and recomputed their likelihood ratios under the new single-board policies. The earlier A2C weights and four-start training returns played no role. This check required **zero additional Karel executions**. The 95% percentile intervals resample both optimizer seeds and shared held-out draws over 20,000 replicates. [Accounting and weight column definitions](solution_probability/accounting.json) · [Successful-draw weights](solution_probability/successful_draws.jsonl.gz)

From the repository root, using the [pinned environment](../../synthesis_study/README.md#reproduce):

```sh
source /private/tmp/rl-proxy-sokoban-venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/private/tmp/rl-proxy-mpl
python -m synthesis_study.fixed_staircase --upstream /private/tmp/rl-proxy-karel-published
python -m synthesis_study.fixed_staircase_report
python -m synthesis_study.fixed_staircase_probability --upstream /private/tmp/rl-proxy-karel-published
```

The first command after setup runs the searches. The other two analyze saved data. The ten-second limit makes the number of executions completed by an unfinished run machine-dependent. [Per-candidate logs](runs/) · [Execution totals and best returns](summary.csv)
