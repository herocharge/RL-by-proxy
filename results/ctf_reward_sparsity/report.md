# Deeper reward sparsity on CTF chains

## Question and controlled schedules

Does earlier feedback for deeper hosts help the seven search methods under the same three-second wall-time cap? The environment transitions, goal, program size, seeds, and original three early checkpoint rewards were unchanged. A new **0.4 total deeper-host reward** was allocated in three ways, each paid only once when a program first obtained a user shell on the designated host:

| Schedule | 12-host checkpoint hosts | 24-host checkpoint hosts | Reward per checkpoint |
|---|---|---|---|
| Near goal (`late`) | 10 | 22 | 0.4 |
| About every three hosts (`periodic`) | 2, 5, 8, 10 | 2, 5, 8, 11, 14, 17, 20, 22 | 0.4 divided equally |
| Every deeper host (`dense`) | 2–10 | 2–22 | 0.4 divided equally |

All three schedules award the same total 0.4 on a complete successful chain. The earlier no-deeper-reward (`none`) results are shown as **context**, marked `None*` in the plots. They came from the prior three-second study on the same seeds and host counts and have 0.4 less total available shaping reward, so they are not part of the equal-total comparison. The default `none` environment remains behaviorally unchanged. A feasibility program gets the same final return under `late`, `periodic`, and `dense`; it was used only for validation, never for candidate selection.

Each method and seed started from scratch. We used hosts 12 and 24, seeds 0–4, and a three-second wall-clock cap per run, with no evaluator-call or proposal cap. A single evaluation in progress could finish just after the deadline; the largest observed overrun was under 10 milliseconds. The individual simulator episode limit remained 100 steps for these sizes; a known successful 24-host program needs 72. Distinct-behavior grouping was recomputed inside each seed's time cap. The three new schedules generated 210 fresh runs; the 70 `none` rows were copied from the earlier scaling study.

## Solutions found within three seconds

Entries are solved seeds out of five, ordered as `None* / near goal / periodic / dense`.

| Method | 12 hosts | 24 hosts |
|---|---:|---:|
| Uniform random | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Original hill | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Terminal REINFORCE | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Sideways hill | 1 / 0 / **5 / 5** | 0 / 0 / **5 / 5** |
| Categorical CEM | 1 / 1 / **4 / 4** | 0 / 0 / 0 / 0 |
| Distinct-behavior random | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Trace-cache hill | 1 / 1 / 2 / 2 | 0 / 0 / 0 / 0 |

With five seeds, the two-sided 95% Wilson intervals are broad: 0/5 corresponds to 0–43%, 1/5 to 4–62%, 2/5 to 12–77%, 4/5 to 38–96%, and 5/5 to 57–100%. `summary.csv` contains exact intervals and median best return, first-solution time, evaluator calls, proposals, and deepest host reached; `per_seed.csv` contains every run.

![Solution counts and median depth under four deeper-reward schedules](reward_sparsity_summary.png)

The next figure keeps seed 0 fixed and shows the deepest host found so far over time for each schedule. A star marks the first evaluated solution. The `None*` line comes from the earlier run; the three equal-total schedules were run together for this study.

![Search depth over time at twelve hosts](reward_sparsity_paths.png)

## Interpretation

**Reward placement mattered more than reward density per se.** A single 0.4 checkpoint near the goal provided almost no guidance until a candidate had already traversed nearly the whole chain. Spreading the same total reward across intermediate hosts gave sideways hill a usable series of improvements: it solved every tested 12- and 24-host seed. Giving a checkpoint about every three hosts performed as well as giving one at every host on this small sample. Dense rewards are not shown to be superior to periodic ones.

CEM also benefited at 12 hosts (1/5 near-goal versus 4/5 periodic or dense) and reached a median of host 12 rather than host 9 at 24 hosts, but still solved no 24-host seed. Trace-cache hill improved from 1/5 to 2/5 at 12 hosts and reached a median of host 9 rather than host 6 at 24 hosts; it also solved no 24-host seed. Original hill, terminal REINFORCE, and the reward-blind random methods saw no solution-rate improvement in this time window. Random methods do not use return to choose programs, so reward changes can affect them only through small timing and throughput differences. The 24-host sideways-hill median best return rose from 0.4 near-goal to 1.898 with either periodic or dense rewards.

These are exploratory five-seed findings on one deterministic chain per size. The schedules keep total deeper reward fixed but change the magnitude of each individual checkpoint; that is inherent in varying the number of checkpoints at fixed total. The comparison isolates the **placement and spacing of a fixed reward budget**, not a universal effect of reward shaping.

## Reproduce

From the repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m ctf.scaling_study \
  --seconds 3 --hosts 3 6 12 24 --seeds 0 1 2 3 4 \
  --output results/ctf_scaling
PYTHONDONTWRITEBYTECODE=1 python -m ctf.reward_sparsity_study \
  --seconds 3 --hosts 12 24 --seeds 0 1 2 3 4 \
  --baseline results/ctf_scaling --output results/ctf_reward_sparsity
MPLCONFIGDIR=/private/tmp/ctf_matplotlib \
  PYTHONDONTWRITEBYTECODE=1 python -m ctf.plot_reward_sparsity \
  --output results/ctf_reward_sparsity --hosts-for-paths 12 --seed 0
PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.test_ctf tests.test_ctf_study -q
```

The runner resumes completed combinations in the same output directory and refuses a changed configuration there. `settings.json` records each checkpoint set and the baseline source.
