# CTF chain scaling study

## Design

The fixed three-host simulator remains the compatibility case. `ChainSpec(num_hosts)` extends its deterministic credential chain: host 0 yields the first credential on a user shell, each interior host yields the next credential on root, and root on the final host sets `success=True`. Programs keep a four-rule decision list plus default action for each **three-host segment**. Thus 3, 6, 12, and 24 hosts have 9, 18, 36, and 72 categorical program choices. A one-segment program can still be reused across any chain length, so chain depth and policy size can be varied separately.

The reward retains the original three early checkpoints and step penalty. No new reward is provided for deeper intermediate hosts. This makes the terminal objective increasingly delayed; the depth measure below is reported separately and was not given to the search methods as reward. The simulator still caps an individual episode at `max(100, 4 × hosts)` steps so looping programs terminate. A known feasibility program solves all tested sizes within this limit: it needs 9, 18, 36, and 72 steps respectively. It was used only for validation, never candidate selection.

Each method and seed started from scratch on the same instance for that host count. The search stopped by **three seconds of wall time**, with no evaluator-call or proposal cap. One evaluation already in progress could finish just after the deadline. Terminal REINFORCE model initialization was inside the clock; the Python/Torch import was preloaded before timed runs. Distinct-behavior random search recomputed its DSL grouping inside every seed's clock (median about 1.5 seconds), so its preprocessing cost is included. Runs were sequential.

## Solutions found within three seconds

| Method | 3 hosts | 6 hosts | 12 hosts | 24 hosts |
|---|---:|---:|---:|---:|
| Uniform random | 5/5 | 1/5 | 0/5 | 0/5 |
| Hill climbing | 5/5 | 4/5 | 0/5 | 0/5 |
| Terminal REINFORCE | 1/5 | 0/5 | 0/5 | 0/5 |
| Hill with sideways moves | 5/5 | 5/5 | 1/5 | 0/5 |
| Categorical CEM | 4/5 | 5/5 | 1/5 | 0/5 |
| Distinct-behavior random | 5/5 | 4/5 | 0/5 | 0/5 |
| Hill with trace cache | 5/5 | 5/5 | 1/5 | 0/5 |

These are five-seed exploratory estimates. The two-sided 95% Wilson intervals are wide: 0/5 means 0–43%, 1/5 means 4–62%, 4/5 means 38–96%, and 5/5 means 57–100%. Exact intervals, median solution times, evaluator calls, proposals, deepest reached host, and best return are in `summary.csv`; every run is in `per_seed.csv`.

![Success and deepest reached host by chain size](scaling_summary.png)

## What the search paths show

The plots use sampled **actual evaluator calls** as dots. The line is the deepest host reached so far; a star marks the first evaluated solution. The annotation gives total evaluator calls and candidate proposals during the full three-second run. `search_paths.png` holds seed 0 fixed across methods. The plot below chooses each method's earliest successful seed at that size, if one exists; otherwise it chooses a seed with maximum depth. It is illustrative, not an unbiased performance comparison.

![Illustrative search paths on six- and twelve-host chains](search_discoveries.png)

At six hosts, sideways hill, CEM, and trace-cache hill solved every seed. The trace cache made only a median 81 simulator evaluations but about 891,000 proposals, reusing outcomes when candidates matched a prior rollout's observed actions. Terminal REINFORCE managed about 1,210 evaluations and did not solve any six-host seed.

At twelve hosts, sideways hill, CEM, and trace-cache hill each solved one seed. Their median deepest hosts were 9, 9, and 6 (target host 11). Uniform random and original hill usually stopped around host 3. At 24 hosts no seed solved; the strongest median depth was host 9 (target host 23). Search difficulty here combines a longer credential chain, a larger program, and reward that stops shaping after the early hosts. The curves should not be read as a pure effect of network size alone.

## Reproduce

From the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m ctf.scaling_study \
  --seconds 3 --hosts 3 6 12 24 --seeds 0 1 2 3 4 \
  --output results/ctf_scaling
MPLCONFIGDIR=/private/tmp/ctf_matplotlib \
  PYTHONDONTWRITEBYTECODE=1 python -m ctf.plot_scaling \
  --output results/ctf_scaling --seed 0
PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.test_ctf tests.test_ctf_study -q
```

The runner resumes completed method/seed/size combinations in the same output directory and refuses a changed configuration there. For a new configuration, use a new output directory. The study used the same hill restart threshold (30), CEM batch size (64), elite fraction (0.20), and smoothing (0.10) as the earlier baseline study.
