# Can a longer maze distinguish the seven search methods?

All seven methods found a program that reached the goal on all ten search seeds. The frozen generator had the lowest median at **137 executions**. The two trace-guided hill climbers tried exactly the same programs as plain hill climbing on every seed. A2C and REINFORCE also tried identical programs on every paired seed. A more complicated route gave Karel more to do during execution, but gave these learners little help choosing the next program.

## The board

We used the published 12×12 Karel `MazeSparse` generator. Before running search, we looked for a shortest route with at least 20 cell moves, six changes of direction, and two junctions along the route. Generator seed 0, the first seed inspected, met all three conditions. A breadth-first traversal of the wall map gives **21 moves, six turns, and six interior junctions** (squares with at least three open neighbors). The four-rise staircase took eight cell moves. This describes the geometry; the methods received no route information from that traversal.

```text
############
############
#...#.....##
###.#.###.##
#.#.....#.##
#.#.#####.##
#.....#...##
#.#######G##
#...#.#...##
#.###.###.##
#>..#.....##
############
```

`>` is the robot at row 10, column 1, facing east. `G` is the goal at row 7, column 9. A dot is open floor and a hash is a wall. Each real execution restores this exact board and pose. The native reward is +1 for reaching the marker and zero for every unsuccessful run. The staircase could also give −1 for leaving the stairs. Thus both geometry and the available failure feedback differ across the two experiments.

## What each method does

| Method | How it picks the next program | Median executions to first success | Solved by 500 |
|---|---|---:|---:|
| Published hill climbing | Mutates its current program, takes the first strict improvement, and samples a fresh program if its neighbors give no improvement. | 143 | 9/10 |
| Hill + complete-program model | Makes the same mutations. A model trained on observed actions and their consequences imagines each whole candidate and ranks them by predicted return. | 143 | 9/10 |
| Hill + partial-program model | Keeps a mutation’s control structure and early action choices, samples two ways to fill its later action slots, and ranks the original mutation by the average imagined return. | 143 | 9/10 |
| Frozen generator | Samples a fresh program one grammar choice at a time using fixed probabilities. Every legal program can be sampled under the constructor's grammar and size limits. | **137** | 9/10 |
| REINFORCE | Samples programs and uses each final return relative to a running baseline to adjust the construction choices that produced it. | 194 | **10/10** |
| Advantage actor–critic (A2C) | Trains a critic to predict the return of completing a partial program. Uses the estimated advantage of each sampled choice to update the constructor. | 194 | **10/10** |
| Proximal policy optimization (PPO) | Uses an actor and critic, then takes several updates per batch with a clipped objective that limits the incentive to change choice probabilities too quickly. | 169.5 | 7/10 |

All 70 searches finished within the ten-second limit. PPO had a lower median than A2C, but three PPO seeds took more than 1,000 executions, including one that took 9,522. The frozen generator beat A2C on four paired seeds, A2C beat it on three, and they tied on three. Ten seeds on one board give little basis for a general ranking. [Per-seed outcomes](per_seed.csv) · [Paired comparisons](paired.csv) · [Counts and intervals by budget](success_by_budget.csv) · [Discovery curves](discovery.pdf)

## Why several methods tied exactly

Before any search found the marker, every real return was zero. Plain hill climbing therefore had no improving mutation until a solution. The complete-program model ran 1,700 imagined executions and the partial-program model ran 3,083. They could learn what a movement did to the local sensors, but their ranking score used predicted reward. All the rewards available for training were zero. Both kept the original proposal order every time, which the saved program sequences confirm.

The policy-gradient constructors received the final score after each completed program. The A2C critic started at zero; the return supplied no reason to move it away from zero. With zero advantage, REINFORCE and A2C both updated from their shared entropy bonus, which encourages variety in the grammar choices. Their program sequences matched on all ten seeds. PPO takes four updates per batch, so the entropy term can change its sampler differently. Search stops at first success, before the first positive reward can train any constructor.

## A short solution to a winding route

PPO’s first solution on seed 0, at execution 43, began with `if frontIsClear` followed by `while noMarkersPresent { turnLeft move }`. We tested that loop alone after the comparison. It reached the marker in **134 robot actions and 33 successful cell moves**. Karel turns around in place when a move hits a wall under this benchmark’s collision rule. A controller can consequently use a two-instruction loop to navigate a route that looks much more elaborate on paper. Both this maze and the staircase illustrate why a long path need not require a long program. [Isolated loop execution](loop_check.json) · [Seed 0 candidate log](runs/ppo_0.jsonl.gz)

## Reproduction

The one-board runner used optimizer seeds 0–9, the staircase study’s methods and hyperparameters, a ten-second limit per method and seed, and no execution cap. Every training or repeated execution counted. The audit checked every logged return and first success. Search consumed **28,021 real executions**, plus one separately counted post-study loop check. Computing the shortest path did not execute any candidate. [Full settings and board checksum](settings.json) · [Search totals and runtime](summary.csv) · [Staircase comparison](../karel_single_staircase/report.md)

```sh
source /private/tmp/rl-proxy-sokoban-venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/private/tmp/rl-proxy-mpl
python -m synthesis_study.fixed_staircase --board maze --upstream /private/tmp/rl-proxy-karel-published
python -m synthesis_study.fixed_staircase_report --board maze
```
