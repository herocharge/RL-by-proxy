# Fixed three-node CTF baseline study

All runs used only the in-memory `ctf.env.evaluate` simulator. A solution means its `success` flag was true. Each method and seed started with a fresh optimizer state on the same fixed instance. Budgets count actual evaluator calls, including repeated programs and REINFORCE training calls. The census and reference program were not used for candidate selection.

## Reproduction of committed 500-call comparison

The original three method algorithms were rerun on seeds 0–4 at 500 evaluator calls each (7,500 calls total). All 15 outcomes exactly matched `results/ctf/per_seed_metrics.csv`: first success, best return, success flag, and best program ID. Hill seed 4 first succeeded at call 19; the other 14 runs had no success by 500. Wall-clock times differ from the committed measurements, as expected from a new run. The full comparison, including both sets of times, is in `reproduction_comparison.csv`. The subsequent code reorganization preserved these 15 outcomes in regression checks.

## Success by evaluator calls

Cells show solved seeds out of 30, followed by a two-sided 95% Wilson confidence interval for the success fraction. Runs that exhausted the budget remain in the denominator. A run that certified full trace-cache coverage before 2,000 calls remains in the denominator at every threshold.

| Method | 100 | 250 | 500 | 1,000 | 2,000 |
|---|---:|---:|---:|---:|---:|
| Uniform random | 0/30 (0–11%) | 1/30 (1–17%) | 2/30 (2–21%) | 6/30 (10–37%) | 8/30 (14–44%) |
| Hill, original | 2/30 (2–21%) | 3/30 (3–26%) | 5/30 (7–34%) | 12/30 (25–58%) | 19/30 (46–78%) |
| Terminal REINFORCE | 0/30 (0–11%) | 1/30 (1–17%) | 7/30 (12–41%) | 10/30 (19–51%) | 10/30 (19–51%) |
| Hill, sideways | 3/30 (3–26%) | 12/30 (25–58%) | 22/30 (56–86%) | 29/30 (83–99%) | 30/30 (89–100%) |
| Categorical CEM | 0/30 (0–11%) | 0/30 (0–11%) | 0/30 (0–11%) | 14/30 (30–64%) | 15/30 (33–67%) |
| Distinct behavior random | 4/30 (5–30%) | 7/30 (12–41%) | 10/30 (19–51%) | 12/30 (25–58%) | 23/30 (59–88%) |
| Hill, trace cache | 30/30 (89–100%) | 30/30 (89–100%) | 30/30 (89–100%) | 30/30 (89–100%) | 30/30 (89–100%) |

The separate census-derived uniform-random reference is 2.0%, 5.0%, 9.7%, 18.5%, and 33.6% at the same thresholds. It uses the committed count of 860 successful programs among 4,194,304 legal programs and the with-replacement formula `1 − (1 − 860/4194304)^calls`. These are exact reference probabilities for independent uniform program draws, not seed confidence intervals. See `uniform_random_reference.csv`.

## Return and time at stopping

Mean best return includes all 30 seeds. Wall time is the median per seed and excludes the separately reported DSL grouping step. The per-seed file contains every run's best return, first success call, elapsed time, evaluator calls, candidate proposals, cache hits, and stop reason.

| Method | Mean best return | Median wall time | Median evaluator calls | Median proposals |
|---|---:|---:|---:|---:|
| Uniform random | 0.563 | 0.112 s | 2,000 | 2,000 |
| Hill, original | 1.037 | 0.109 s | 2,000 | 2,000 |
| Terminal REINFORCE | 0.642 | 2.693 s | 2,000 | 2,000 |
| Hill, sideways | 1.572 | 0.106 s | 2,000 | 2,000 |
| Categorical CEM | 0.858 | 0.101 s | 2,000 | 2,000 |
| Distinct behavior random | 1.202 | 0.120 s | 2,000 | 2,000 |
| Hill, trace cache | 1.586 | 1.523 s | 31 | 184,880 |

DSL-only grouping found 95,572 distinct observation-to-action behaviors among 4,194,304 legal programs and took 1.52 s once, separately from per-seed time. The trace-cache method made 8,285,126 proposals across seeds, of which 8,284,196 were cache hits. Every trace-cache seed stopped at 31 evaluator calls because evaluated traces covered all DSL behaviors. Its first evaluated success occurred between calls 5 and 18 (median 14). No unseen evaluator outcome was read from the census.

## Settings and commands

- Original random, hill, and terminal REINFORCE: same decisions and RNG order as the committed `ctf_experiment.run`; hill restarts after 30 non-improving mutations. The refactored runner has regression checks against all 15 committed 500-call outcomes.
- Sideways hill: same mutation and restart logic; an equal-return proposal is accepted only if that program has never been proposed before in that seed. The seen-program set spans restarts.
- CEM: independent categorical distribution per DSL slot, batch size 64, elite fraction 0.20 (13 elites for a full batch), uniform smoothing 0.10. Elite cutoff ties use a seeded random key assigned to each batch candidate. The final partial batch is updated after evaluation.
- Distinct behavior random: enumerate all 16 possible sensor observations using only `ctf.dsl`, group programs by their complete action mappings, choose the first lexicographic program per group, then shuffle groups with the seed and evaluate without replacement.
- Trace cache: same hill proposals and 30-failure restarts. For each candidate, reuse an evaluated rollout when the candidate's actions match that rollout on every observation it encountered. The simulator resets deterministically. Cache matches do not increment evaluator calls; proposals and hits are counted. Once all DSL behaviors are covered by evaluated traces, the seed stops with unused call budget.

Run from the repository root:

```sh
python -m ctf.baseline_study reproduce --output results/ctf_baseline_study
python -m ctf.baseline_study expand --output results/ctf_baseline_study
python -m ctf.baseline_study summarize --output results/ctf_baseline_study
PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.test_ctf tests.test_ctf_study -q
```

## Interpretation

Sideways moves substantially improved the original hill climber under the same 2,000-call budget: 30/30 versus 19/30 solved, with similar per-seed wall time. Distinct-behavior random search reached 23/30, while CEM reached 15/30 and terminal REINFORCE 10/30. The observed uniform-random result, 8/30, is consistent with its census reference curve given only 30 seeds.

Trace deduplication achieved the fewest evaluator calls, with success by call 18 in every seed. Its advantage is specifically in evaluator calls: it spent many more candidate proposals and a median 1.523 s per seed, compared with 0.109 s for the original hill climber. This result depends on the fixed, deterministic simulator and its small 16-observation DSL alphabet; the trace-cache comparison should be read with both calls and proposal/time costs visible.
