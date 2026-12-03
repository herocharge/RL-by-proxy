# Does imagining duration save real executions on LS20 level 1?

**Direct REINFORCE on actual duration solved 3/10 seeds. The archived world-model method solved 10/10 and cleared earlier on nine of the ten paired seeds.** By 1,000 real executions, the world-model method had solved six seeds and the direct baseline had solved zero. Both training scores saturated at 25 actions. [Paired results](per_seed.csv)

| Optimizer seed | Actual-duration REINFORCE, first clear | World model using predicted duration, first clear |
|---:|---:|---:|
| 0 | 1,674 | 982 |
| 1 | >2,048 | 1,232 |
| 2 | >2,048 | 939 |
| 3 | >2,048 | 988 |
| 4 | >2,048 | 894 |
| 5 | 1,409 | 1,647 |
| 6 | >2,048 | 1,865 |
| 7 | 1,877 | 182 |
| 8 | >2,048 | 673 |
| 9 | >2,048 | 1,740 |

A value of >2,048 means the search used its entire budget without a clear. The world-model method reached five solves by execution 982. The direct baseline had too few solves to estimate its median time to clear. The three direct winners cleared on real actions 35, 32 and 33 for seeds 0, 5 and 7 respectively. All would have been missed if the training horizon had also truncated real play.

**Counting failed runs at the full budget, the mean number of executions spent per seed was 1,929.6 for direct REINFORCE and 1,114.2 for the world-model method, a 42.3% reduction.** These are costs up to a clear or the cap. The seven unsuccessful searches have unknown eventual solution costs. Across seeds, direct REINFORCE used 19,296 new real executions and 398,426 real actions. The comparator used 11,142 archived executions and 943,221 real actions. It selected programs that ran longer, so its advantage in the project's unit of cost, program executions from reset, came with more individual game actions.

The comparison shows that observed duration alone can discover solutions on this level. Under the same execution budget, screening candidates and training on imagined durations together produced more reliable discovery. The comparison leaves open how much each part contributed.

## Experimental setup

Each optimizer seed from 0 through 9 started a fresh 32-unit GRU constructor on the same LS20 level-1 reset. Each search stopped at its first official level clear or after 2,048 real program executions. Repeated programs and programs that took zero actions each cost one execution. Both methods kept the original limit of 100 real actions per program. A level clear after action 25 still counted as a success.

Direct REINFORCE sampled a batch of 16 complete programs from its grammar-constrained policy and executed them in sampling order. A program taking 12 real actions received a training score of 12/25. Any program taking at least 25 received 1, even if it earned zero game reward. Only the official game return determined when the search stopped. The constructor updated after each complete batch that search continued past, using the original direct REINFORCE settings including Adam at 0.001, an exponential moving-average baseline with decay 0.95, and an entropy coefficient of 0.001. Its real executions supplied all its training examples. [Constructor settings](../../synthesis_study/policy_search/settings.json) · [Training and stopping rules](../../synthesis_study/policy_search/study.py)

The comparator was the archived **learned constructor trained and ranked by predicted duration**. It sampled eight three-token prefixes and two completions per prefix, estimated up to 25 actions for each of the 16 candidates using its tabular world model, and executed one. The first 16 real selections were random warm-up. Thereafter it chose the prefix with the highest mean predicted duration and the longer-scoring completion from that prefix. It used scores from all 16 imagined candidates to train the constructor, with prefix and sibling comparisons and updates in blocks of eight real executions. Both methods use the same grammar, GRU architecture and optimizer seeds. The comparison measures the complete world-model method, including screening candidates before deployment, additional training scores and its different update schedule. [Archived level-1 experiment](../ls20_ablation/report.md) · [Model-based selection and updates](../../synthesis_study/ls20/exploration.py)

The audit checked the training score against the real action count on every direct execution and checked each clear against the official reward in its saved trace. All 160 programs and traces in the ten initial batches matched the archived direct REINFORCE runs before their training scores could affect sampling. All verification used saved records and required zero additional game executions.

## Reproduction

From the repository root, with the pinned LS20 game and grammar installed, run the following command. Four single-threaded workers run independent seeds. The command reuses completed seeds in its output directory. To reproduce from scratch, supply a new directory with `--out`.

```sh
export MPLCONFIGDIR=/private/tmp/rl-proxy-ls20-mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
/private/tmp/rl-proxy-ls20-venv/bin/python -m synthesis_study.ls20.actual_duration \
  --source /private/tmp/rl-proxy-ls20-download/ls20.py \
  --upstream /private/tmp/rl-proxy-karel-published --workers 4
```

[Paired first-clear counts, actual actions and wall times](per_seed.csv) · [Every newly executed program, score and trace](runs/) · [Experiment runner](../../synthesis_study/ls20/actual_duration.py)
