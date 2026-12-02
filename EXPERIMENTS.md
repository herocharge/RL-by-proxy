# Experiment record

This index links each study to its evidence. For figures on program construction under a real-execution budget, start with the first three entries. Keep their fixed-board or fixed-start results separate from the older experiments that train across instances.

| Study | Question | Record |
|---|---|---|
| 2026-12-01 · Ten-second follow-up | How many actual executions preceded first success once search could pass 100? | [Per-seed counts and comparison](results/synthesis_timed/report.md) · [Timing and replay commands](results/synthesis_timed/protocol.md) |
| 2026-12-01 · Published and classical synthesis methods | Does linear GP solve Sokoban, and does using a trace model to order a published Karel hill climber's candidates save executions? | [Results and raw data](results/synthesis_comparison/report.md) · [Methods and replay commands](synthesis_study/README.md) · [Figure for presentations](results/synthesis_comparison/comparison.pdf) |
| 2026-12-01 · Sokoban pilot, revision `3e40023` | How do direct search, trace models, nonlearned and learned constructors perform under the same execution cap? | [Results, controls and exploratory follow-up](results/sokoban_proxy/report.md) · [Settings](sokoban_proxy/README.md) |
| Causal and evidence pilots, revisions `e0e2a04` and `d1ac0e7` | How difficult were the revised symbolic environments for direct search? | [Causal pilot](results/ctf_causal_pilot/report.md) · [Evidence pilot](results/ctf_evidence_pilot/report.md) |
| Earlier symbolic simulator studies, revision `272f545` | How did baseline performance vary with budget, problem size, reward sparsity and model guidance? | [Baselines](results/ctf_baseline_study/report.md) · [Scale](results/ctf_scaling/report.md) · [Reward sparsity](results/ctf_reward_sparsity/report.md) · [Execution cap](results/ctf_call_capped/report.md) · [Model-based search](results/ctf_model_based/report.md) |
| Cross-instance learning experiments | What did trace feedback and amortization contribute on a decomposable task? | [Project results and limitations](results_summary.md) |
| Original fixed-maze pilot | How did direct search and REINFORCE compare on the initial program language? | [Configuration](results/full/configuration.json) · [Per-seed outcomes](results/full/per_seed_metrics.csv) · [Individual evaluations](results/full/all_evaluations.csv) |

## Using these results in the course report

- The Sokoban calibration result supports within-board sample efficiency under a strong local model of movement. Report the two unsuccessful public-board comparisons alongside it.
- Karel provides the direct comparison to a published synthesis method. The 100-execution pilot produced identical best returns and solve counts for every paired task and seed. The ten-second follow-up recovered first-solution counts beyond 100. All three methods solved all ten maze seeds at identical counts (median 590). On stairs, the median was 1,474 for hill climbing and 942 for the partial-program model. The latter beat hill climbing on four paired seeds and took more executions on six. Cite the budget and the paired outcomes together.
- Count one real execution for running one complete program from one initial state. In Karel, scoring one candidate costs four actual executions. The study reports training executions, repetitions, primitive steps, model predictions and independent validation separately. The historical reports define their own units and stopping conditions.
- The new study archives the protocol, source revisions, raw program records, per-seed CSVs, generation scripts, and both positive and negative results. Its success intervals include budget-exhausted runs. The numbers describe optimizer variation on fixed tasks. Generalization to unseen boards or new starts requires a different evaluation.
