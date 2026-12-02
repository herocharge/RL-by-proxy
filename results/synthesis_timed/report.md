# How many actual executions to the first solution?

Each method started from scratch on the same tasks and optimizer seeds as the 100-execution pilot. This time the limit was ten seconds per seed, with no limit on actual executions. The last column shows how many executions unfinished runs completed. The eventual first solution for each such run lies beyond its recorded count, if it occurs.

| Task | Method | Solved | Median executions, all seeds solved | First solution range | Executions completed in timed-out runs |
|---|---|---:|---:|---:|---:|
| Calibration | Linear GP | 5/5 | 359 | 14–3,132 | — |
| Calibration | Learned model + beam | 5/5 | 17 | 17 | — |
| Boxoban 0 | Linear GP | 0/5 | — | — | 36,143–43,230 |
| Boxoban 0 | Learned model + beam | 0/5 | — | — | 12,812–13,866 |
| Boxoban 1 | Linear GP | 0/5 | — | — | 42,367–43,105 |
| Boxoban 1 | Learned model + beam | 0/5 | — | — | 13,703–13,848 |
| Stairs | Published hill climber | 10/10 | 1,474 | 408–2,684 | — |
| Stairs | Model, complete programs | 10/10 | 1,464 | 412–2,656 | — |
| Stairs | Model, partial programs | 10/10 | 942 | 344–3,272 | — |
| Maze | Published hill climber | 10/10 | 590 | 48–1,016 | — |
| Maze | Model, complete programs | 10/10 | 590 | 48–1,016 | — |
| Maze | Model, partial programs | 10/10 | 590 | 48–1,016 | — |
| Top off | Published hill climber | 0/10 | — | — | 2,832–10,136 |
| Top off | Model, complete programs | 0/10 | — | — | 4,348–8,848 |
| Top off | Model, partial programs | 0/10 | — | — | 3,016–8,432 |

An actual execution means running one complete program on one start. Testing a Karel candidate costs four executions. The median is the midpoint of the two middle counts when there are ten seeds. Each seed remains in its group.

These 120 fresh searches consumed **827,470 actual executions**, including initialization, training and repeated candidates. Actual wall times for unfinished runs were 10.000–10.088 seconds, including any candidate already admitted when time expired. The program sequence through 100 executions or first success matched in 105/105 runs with historical program records. Best return through that point matched in 120/120 runs.

![Executions preceding success or timeout, with one point per seed](first_solutions.png)

[Protocol and exact commands](protocol.md) · [Vector figure](first_solutions.pdf) · [Summary CSV](summary.csv) · [Success by execution budget](success_by_budget.csv) · [Prefix checks](prefix_checks.csv)

[Sokoban seeds](sokoban.csv) · [Stair-climbing seeds](StairClimberSparse.csv) · [Maze seeds](MazeSparse.csv) · [Top-off seeds](TopOff.csv)
