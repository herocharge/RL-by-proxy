# Probability of sampling any program that solves the Karel staircase

Across ten A2C training seeds, the estimated chance that one fresh program reaches the goal from all four starts rose from **0.2731%** for the frozen generator to **0.2773%** after 10 updates. At each seed's last update before its first solution, the estimate was **0.2781%**. Both intervals for the change include zero.

| A2C checkpoint | Estimated successes per 1,000 programs | Relative change from frozen (95% interval) | Seeds with higher point estimates |
|---|---:|---:|---:|
| Frozen generator | 2.731 | Reference | — |
| After 10 updates | 2.773 | +1.51% (−0.60% to +3.85%) | 7/10 |
| At first discovery | 2.781 | +1.83% (−2.86% to +6.62%) | 6/10 |

Ten updates use 160 training programs and 640 real executions for every seed. The discovery checkpoints range from 10 to 54 updates. They are the policies that sampled the first solution, before learning from its reward. The first comparison holds training effort fixed. The second describes the stopping rule used in the original experiment.

Seed 0 illustrates why following one successful program can give the wrong impression. Its exact winning sequence became 6.03% more likely. At the same checkpoint its estimated probability of sampling **any** solution fell by 4.26% relative to the frozen policy (95% interval −6.43% to −1.99%). Across seeds the discovery estimates range from −8.33% to +8.94%. The original first-discovery results and this comparison answer different questions. Earlier discovery in a finite search also depends on which programs happen to be sampled. [Per-seed figure with 95% intervals](per_seed.pdf) · [Per-seed estimates](per_seed.csv) · [Across-seed estimates](summary.csv)

## Measurement

We reconstructed the archived A2C policies for all ten seeds using their recorded training returns. Every one of the 3,459 evaluated programs matched the archive in order. A fresh, independent stream from the frozen generator supplied 65,536 complete program draws. A draw counted as successful when its program earned +1 on starts 0, 1, 2 and 3. The frozen sample contained 179 successful draws representing 178 distinct programs. Repeated draws retained their full sampling weight.

We used **importance sampling** to estimate each A2C policy's success probability. If a successful sequence of grammar choices was twice as likely under A2C as under the frozen generator, it contributed twice as much to A2C's estimate. Each unsuccessful draw contributed zero. We summed the weighted successes and divided by all 65,536 draws. The frozen generator gives every legal construction positive probability, so every solution A2C could sample has a chance to enter the estimate. The likelihood ratio is computed from all the grammar choices that built a program. It requires no model of the robot or estimates of missing rewards.

The frozen rate is a direct sample frequency. A2C rates are estimates under each reconstructed policy, computed with the same held-out draws. The smallest effective sample size among the 20 sets of successful-draw weights was 138.6 out of 179, using the squared sum of weights divided by the sum of squared weights. The across-seed estimates weight each training seed equally. The 95% percentile bootstrap intervals use 20,000 replicates that resample both training seeds and held-out draws. Each replicate uses the same resampled draws for all policies, preserving the pairing with the frozen control. Per-seed intervals resample only held-out draws and are pointwise. These estimates apply to the original four starts, which include one duplicated configuration.

## Execution counts and reproduction

The diagnostic used **44,651 additional Karel executions**. We evaluated 44,117 distinct programs on the four-rise start first, then evaluated the remaining three starts for all 178 that passed. Each passed all three. Exact repeats reused their deterministic outcomes on 21,419 draws. None of the diagnostic executions fed into training. Policy reconstruction needed zero new Karel executions. [Execution counts and settings](accounting.json) · [Successful draws and likelihood ratios](successful_draws.jsonl.gz)

Run from the repository root with the original study environment and pinned Karel checkout. The diagnostic fixes the held-out generator seed to 20261201, draws in batches of 128 and uses bootstrap seed 613.

```sh
env MPLCONFIGDIR=/private/tmp/rl-proxy-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /private/tmp/rl-proxy-sokoban-venv/bin/python -m synthesis_study.policy_search.solution_probability \
  --upstream /private/tmp/rl-proxy-karel-published
```
