# CTF search with an evaluator-call ceiling

## Setup

We repeated the scalable-chain comparison with **at most 2,000 actual simulator evaluations per method, seed, host count, and reward schedule**. There was **no wall-clock limit**. Runtime was measured around each complete run, including model initialization and behavior grouping. Every evaluator call counted, including repeat programs and REINFORCE training calls. All six completed methods reached exactly 2,000 calls in every run. We recorded first solutions at 100, 250, 500, 1,000, and 2,000 calls, keeping unsolved seeds in every denominator.

The runs used seeds 0–9, hosts 12 and 24, and the three equal-total deeper-reward schedules from the prior study: one 0.4 checkpoint near the goal (`late`), the same 0.4 spread about every three hosts (`periodic`), and the same 0.4 spread across every deeper host (`dense`). The original early checkpoints, goal, DSL, mutation, and 30-failure hill restart rule were unchanged. CEM used batches of 64, a 20% elite fraction, and 10% uniform smoothing. The simulator limit was 100 actions per evaluation for both sizes. Candidate selection used no census outcome or feasibility program.

This completes 360 independent runs across uniform random, original hill, terminal REINFORCE, sideways hill, categorical CEM, and distinct-behavior random. Trace-cache hill is discussed separately below because it can make millions of candidate proposals while consuming very few evaluator calls.

## First solutions

Solutions out of ten seeds by 2,000 evaluator calls:

| Method | 12 hosts: near / periodic / dense | 24 hosts: near / periodic / dense |
|---|---:|---:|
| Uniform random | 0 / 0 / 0 | 0 / 0 / 0 |
| Original hill | 0 / 0 / 0 | 0 / 0 / 0 |
| Terminal REINFORCE | 2 / 3 / 3 | 0 / 0 / 0 |
| Sideways hill | 0 / **5 / 5** | 0 / 0 / 0 |
| Categorical CEM | 1 / 0 / 0 | 0 / 0 / 0 |
| Distinct-behavior random | 0 / 0 / 0 | 0 / 0 / 0 |

At 12 hosts with periodic rewards, sideways hill found its first solutions at calls 713, 1,317, 1,463, 1,766, and 1,931. It solved one seed by 1,000 calls and five by 2,000; none by 500. REINFORCE solved three by 2,000 (calls 1,124, 1,495, and 1,719), none by 1,000. At 24 hosts every completed method and reward schedule remained at zero through 2,000 calls. The full threshold data, including the two-sided 95% Wilson intervals, are in `success_curve.csv`. With ten seeds, these intervals are wide: 0/10 is 0–28%, 3/10 is 11–60%, and 5/10 is 24–76%.

![Solutions, chain depth, and runtime under the evaluator-call ceiling](capped_summary.png)

Median deepest host at 24 hosts with periodic rewards was 0 for original hill, 2 for REINFORCE, 3.5 for sideways hill, and 6 for CEM. More depth did not translate into a 24-host solution within 2,000 calls. Median whole-run wall time at 24 hosts was about 0.3–0.5 seconds for the simple search methods, 2.0 seconds for distinct-behavior random including grouping, and 19.4 seconds for REINFORCE. Runtime did not stop any of these runs.

## Does REINFORCE learn here?

We ran a matched frozen-network check: same initialized REINFORCE sampler, seeds 0–9, 2,000 evaluations, and periodic reward schedule, with optimizer updates disabled. The frozen sampler solved 0/10 at 12 hosts and 0/10 at 24 hosts. Updating REINFORCE solved 3/10 at 12 hosts and 0/10 at 24 hosts. This is consistent with its updates helping at 12 hosts, but the ten-seed difference is too small to establish a reliable effect. The frozen check and its settings are saved separately.

## Trace-cache hill under an evaluator-only limit

Trace-cache hill does not have a practical fixed-call completion time on these longer chains: most proposed programs reuse a prior rollout. We made no three-second cutoff in two diagnostic attempts, but stopped them manually when proposal growth became extreme. They are **not included** in the six-method success fractions above.

| Diagnostic (periodic, seed 0) | Observed evaluator calls | Candidate proposals | Result |
|---|---:|---:|---|
| 12 hosts, first solution | 68 | 239,245 | Success after 1.22 s |
| 12 hosts, manually stopped | 231 | 13,177,554 | Stopped after 70.7 s |
| 24 hosts, manually stopped | 121 | 9,790,143 | No solution observed; deepest host 9 after 95.6 s |

The 12-host success is genuinely efficient in **simulator evaluations**, but it required hundreds of thousands of candidate proposals. A call-only budget cannot compare its total search effort fairly with methods making one proposal per evaluation. The 24-host diagnostic cannot establish whether trace-cache hill would solve by 2,000 evaluations.

## Interpretation

The old 24-host sideways-hill wins required 4,138–8,316 evaluator calls on seeds 0–4; the same method solved none of ten 24-host seeds under the 2,000-call ceiling, even with intermediate rewards and no time limit. At 12 hosts, sideways moves and intermediate rewards still gave the highest observed solution rate under this ceiling. Terminal REINFORCE found a few 12-host solutions once it could finish 2,000 updates, but it did not scale to 24 hosts. This supports testing a learner with better credit assignment or reuse across chain segments rather than assuming that more wall time alone will solve the deeper task.

## Reproduce

From the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m ctf.capped_study \
  --calls 2000 --hosts 12 24 --modes late periodic dense \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --methods random hill reinforce hill_sideways cem behavior_random \
  --output results/ctf_call_capped
MPLCONFIGDIR=/private/tmp/ctf_matplotlib PYTHONDONTWRITEBYTECODE=1 \
  python -m ctf.plot_capped --output results/ctf_call_capped
PYTHONDONTWRITEBYTECODE=1 python -m ctf.frozen_reinforce_check \
  --calls 2000 --hosts 12 24 --seeds 0 1 2 3 4 5 6 7 8 9 \
  --output results/ctf_call_capped
PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.test_ctf tests.test_ctf_study -q
```

`settings.json` stores the call ceiling, checkpoint hosts, method settings, and accounting rule. `per_seed.csv` stores best return, deepest host, runtime, evaluator calls, candidate proposals, and first-solution call for every complete run. `summary.csv` stores aggregate results. The trace-cache diagnostic attempts were interrupted manually and are not reproduced by the commands above.
