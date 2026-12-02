# Does trace-guided construction save actual program executions?

On the small Sokoban calibration board, the earlier learned model with beam search solved all five seeds by execution 17. Linear genetic programming solved two of five within 100. On the two public Boxoban boards, both methods solved zero. On Karel, the published hill climber and both model-guided versions tied on first success and best return for every paired task and seed.

## Sokoban

| Fixed board | Linear GP successes | First success in seed order 0–4 | Mean best return | Median peak boxes on targets | Earlier learned model + beam successes |
|---|---:|---|---:|---:|---:|
| Calibration | 2/5 | —, 14, —, —, 56 | −2.2 | 3 | 5/5 |
| Boxoban 0 | 0/5 | —, —, —, —, — | −10.6 | 1 | 0/5 |
| Boxoban 1 | 0/5 | —, —, —, —, — | −10.0 | 2 | 0/5 |

The cap was 100 actual full-program executions per board and seed. A dash means the seed exhausted its budget. Seed 1 solved the calibration board while sampling the initial population. Seed 4 succeeded with a crossover offspring. The model and beam used the same execution cap and board hashes in the earlier pilot. Its first guided proposal was allowed on execution 17. The learned beam reached three boxes on targets on both public boards in all five seeds. Four are required. At five optimizer seeds, the 95% Wilson intervals for 0/5, 2/5, and 5/5 are respectively 0–43%, 12–77%, and 57–100%. [All Sokoban comparators](../sokoban_proxy/report.md)

## Karel

Each seed had 100 real executions. A single candidate runs on four fixed task starts, so search can test at most 25 complete programs. A solution must earn the task's full return on all four starts. Each entry in the final column is the mean of ten seeds' best four-start mean returns.

| Task | Published hill climber | Model ranks complete programs | Model scores partial programs | Mean best return, each method |
|---|---:|---:|---:|---:|
| StairClimberSparse | 0/10 | 0/10 | 0/10 | 0.20 |
| MazeSparse | 1/10 | 1/10 | 1/10 | 0.30 |
| TopOff | 0/10 | 0/10 | 0/10 | 0.00 |

The single successful MazeSparse seed was seed 3. All three methods evaluated the same successful program as their twelfth candidate, at execution 48. At that point each model had performed zero imagined executions on that seed. It was the fresh program sampled after the initial program and ten unsuccessful mutations. In every other task/seed combination all methods used all 100 executions. For MazeSparse the success fraction was 0/10 by 25 and 1/10 by 50, 75 and 100. The 95% Wilson intervals are 0–28% for 0/10 and 2–40% for 1/10. These intervals describe optimizer seeds conditional on the fixed task starts.

The whole-program model performed 2,520 imagined executions and changed the order of 27 of 63 scored neighborhoods. The partial-program model performed 4,432 imagined executions and changed 21 of 62. Both left the order unchanged in all 19 MazeSparse neighborhoods they scored. Their largest measured imagination times per seed were 0.0061 and 0.0107 seconds respectively. The four-second limit never bound. With this constructor, extra time alone would not score additional candidates once it had finished ordering the available neighborhood. Sparse feedback, indistinguishable sensor histories and the small number of available neighborhoods are possible explanations for the tie. This experiment does not isolate their effects.

The result narrows the project claim. A trace-trained model paired with beam search saved executions on one simple, fully observable Sokoban board. Reordering grammar mutations with a short-history model provided no measured gain on these Karel tasks. The two experiments differ in the observation, model, constructor and task. This evidence cannot identify a single cause for that difference. Karel partial scoring fixes the control structure and resamples action bindings. A constructor that learns to select successive grammar productions remains untested here. The Karel study uses the authors' search implementation with a much smaller budget and training panel than their publication. Performance on new task starts was not measured.

![Real-execution outcomes on the Sokoban calibration board and paired Karel scores](comparison.png)

Left shows cumulative solutions for selected methods. The two public Sokoban boards had zero solutions for all three. Right shows best native mean return for each Karel task and optimizer seed. Each cell applies to all three Karel methods. [Vector figure](comparison.pdf)

## Execution accounting and archive

| New phase | Independent optimizer runs | Actual search executions |
|---|---:|---:|
| Sokoban linear GP | 15 | 1,370 |
| Published Karel hill climber | 30 | 2,948 |
| Both Karel model variants | 60 | 5,896 |
| Total | 105 | 10,214 |

Twelve additional Karel executions replayed three saved programs on four starts through the authors' evaluator without instrumentation. All twelve returns matched. Including those checks gives **10,226 new actual executions**. The earlier Sokoban study has its own accounting. Reusing its CSVs for comparison added zero executions.

[Settings, sources and exact commands](../../synthesis_study/README.md) · [Protocol](../../synthesis_study/protocol.json) · [Input hashes and execution totals](manifest.json) · [Success curves and 95% intervals](success_curve.csv) · [Returns and timing](summary.csv) · [Paired Karel comparisons](paired_karel.csv) · [Independent replay checks](validation.json)

| Phase | Per-seed data | Candidate records |
|---|---|---|
| New Sokoban linear GP | [CSV](sokoban_lgp.csv) | [Programs, operators and outcomes](sokoban_lgp.jsonl.gz) |
| Published Karel hill climber | [CSV](karel_baseline.csv) | [Programs and real traces](karel_baseline.jsonl.gz) |
| Karel model variants | [CSV](karel_models.csv) | [Programs and real traces](karel_models.jsonl.gz) |
