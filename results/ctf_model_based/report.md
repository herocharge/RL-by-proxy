# Observable-trace model and nonlearned program construction

## Question and method

Can a model learned from a limited number of real executions help a conventional search planner find a successful DSL policy in fewer real evaluator calls? We used a simple **empirical one-step world model**. Every real evaluation returned a trace. From that trace the model learned the next host, next four-bit observation, reward, and termination following a chosen action. Its inputs were the current host (already passed to the DSL policy), four observation bits, action, and preceding observation/action. It pooled examples across interior hosts and backed off to simpler observable contexts when an exact history was unseen. An imagined rollout repeatedly chose the program's action with the real DSL interpreter and predicted the next observable step. The model did **not** read access arrays, credential sets, simulator transition rules, census outcomes, or feasibility programs.

The fixed search score for an imagined trace was `furthest_host + 2*predicted_success + 0.75*unseen_transition + 0.02*predicted_return - 0.05*backoff_steps`. The unseen-transition term gives an exploration bonus at the reached frontier. This score and all planner settings were chosen before the held-out runs. A real `evaluate(..., trace=True)` call was the only way to verify a solution; all such calls, including the initial 32 random programs per seed, counted against the 2,000-call ceiling. Candidate proposals and imagined model rollouts did not count as real evaluator calls and are reported separately.

Three **non-neural** planners used exactly this model and score: categorical CEM over complete programs (64 candidates per batch, 20% elite, 10% smoothing), beam search over DSL prefixes (width 8, two random completions per expansion), and UCT tree search over DSL prefixes (exploration coefficient 1.4). CEM adapts its categorical search distribution, but none trains a constructor policy network. The beam and UCT constructions use sampled completions to give partial programs an imagined trace. We used a 32-evaluation real batch, refreshed the model after each real evaluation, and kept CEM's slot distribution across batches. All methods avoided real reevaluation of identical DSL behavior maps. Once the thinking pool was spent, remaining evaluator calls used distinct random behaviors. Each method and seed started from scratch.

This follows the learned-model planning pattern in [PETS](https://proceedings.nips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html), with program policies in place of action sequences. [UCT](https://aima.cs.berkeley.edu/~russell/classes/cs294/s11/readings/Kocsis%2BSzepesvari%3A2006.pdf) is the standard tree-search rule, and [execution-based beam search](https://aclanthology.org/N19-1193/) is an established partial-program comparison. The problem of approximating unfinished-program behavior is treated directly by [Nye et al.](https://openreview.net/pdf?id=mCtadqIxOJ).

## Comparison protocol

The pilot used seed 0. The reported main comparison uses **held-out seeds 1–9**, 12- and 24-host chains, periodic deeper rewards, a **2,000 real-evaluator-call cap**, and a **five-second thinking-time pool per seed** for model training, program construction, and imagined rollouts. Actual evaluator runtime was excluded from that pool and measured separately. A run stopped at its first evaluator-confirmed success or the call ceiling. The prior call-capped baselines were compared on the same seeds, environment, and reward schedule; their result files were read only for reporting, never for candidate selection. The new direct depth-CEM control used the evaluator's true deepest-host result, the same 64/20%/10% CEM settings, and behavior deduplication, with no surrogate.

## Results at five seconds of thinking

Solutions by 2,000 **real** evaluator calls; median actual deepest host in parentheses:

| Method | 12 hosts | 24 hosts |
|---|---:|---:|
| Model-guided CEM | **9/9 (11)** | 0/9 (18) |
| Beam search with model | 1/9 (9) | 0/9 (9) |
| UCT with model | 0/9 (3) | 0/9 (3) |
| Direct depth-CEM control | 0/9 (3) | 0/9 (6) |
| Existing sideways hill | 4/9 (9) | 0/9 (6) |
| Existing terminal REINFORCE | 3/9 (1) | 0/9 (3) |
| Existing return-based CEM | 0/9 (1) | 0/9 (6) |

At 12 hosts, model-guided CEM found five solutions by 250 real calls, six by 500, seven by 1,000, and nine by 2,000. Its median first-solution call was **241** and median total wall time **0.69 seconds** among these nine runs. It made a median of 5,185 imagined model rollouts before stopping. Sideways hill found no solution by 500 calls and four by 2,000 on the same seeds. The two-sided 95% Wilson intervals are wide: 9/9 is 70–100%, 4/9 is 19–73%, 3/9 is 12–65%, and 0/9 is 0–30%.

![Success by evaluator calls and 24-host progress](sample_efficiency.png)

The next plot shows the best actual depth after each evaluator call on **one** held-out seed. Stars mark verified solutions. It illustrates how the planners explored on that seed; the aggregate table above is the comparison across seeds.

![Search depth over evaluator calls on seed 1](search_paths.png)

At 24 hosts, the five-second model-CEM runs did not solve the chain, but their median deepest host was **18** versus **6** for existing sideways hill, existing CEM, and direct depth-CEM. This is progress, not a verified solution. A 20-second run found one 24-host solution at evaluator call 481; 1/9 has a 95% Wilson interval of 2–44%.

The direct depth-CEM control matters: supplying true depth to CEM without a trace model still solved 0/9 at 12 hosts. The observed advantage thus is not explained merely by replacing return with a depth score. The model-guided methods used substantially more computation between real calls, so evaluator-call efficiency and wall-clock efficiency should be read separately.

## Reward sparsity and thinking time

In a secondary sparse-reward extension with the same five-second pool but a **single near-goal deeper reward**, model CEM solved **7/9** at 12 hosts (six by 250 real calls) and 0/9 at 24 hosts; the latter reached a median of host 18. On those same sparse-reward seeds, the best of the earlier capped methods solved 2/9 at 12 hosts. This supports the value of observable trace dynamics when intermediate reward feedback is thin, although the model's score explicitly values visible host progress.

The thinking pool is adjustable. At periodic rewards, model CEM yielded:

| Thinking pool per seed | 12-host solutions | 24-host solutions | 24-host median depth |
|---:|---:|---:|---:|
| 1 second | 8/9 | 0/9 | 12 |
| 5 seconds | 9/9 | 0/9 | 18 |
| 20 seconds | 2/9 | 1/9 | 21 |

![Solutions and depth versus thinking time](thinking_time.png)

More thinking did **not** monotonically improve first-solution rate. A plausible explanation is that CEM can exploit errors in an imperfect model when it optimizes imagined traces too aggressively; this is an inference, not established by a trace-fidelity diagnostic. Wall-clock cutoffs also make seeded trajectories sensitive to runtime variation. Two fresh five-second repeats of the nine 12-host seeds solved **7/9 and 7/9**. A repeat of one 20-second seed changed from failure to success. The main 9/9 result should therefore be read alongside these repeats, not as a deterministic rate.

## Limits

- The one-step model uses observable history but can still be non-Markov: different hidden simulator states may produce the same visible context. Backoff can produce false traces.
- The model shares local transitions across interior hosts. This is a declared inductive bias, enabled by the policy-visible host index, and may be less appropriate in environments whose hosts have different dynamics.
- Beam and UCT are standard planner families, but the particular width, completion count, slot order, and five-second budget can limit them. Their poor results do not rule out better implementations.
- We used one deterministic chain per host count and nine held-out seeds. The time-pool sweep is exploratory and was not selected from an independent tuning set beyond the seed-0 pilot.
- This study measures real evaluator-call efficiency. It also records model queries, candidate proposals, thinking time, and total wall time so the computational tradeoff remains visible.

## Reproduce

From the repository root, with `results/ctf_call_capped/` already present:

```sh
PYTHONDONTWRITEBYTECODE=1 python -m ctf.model_based_study \
  --calls 2000 --thinking-seconds 5 --hosts 12 24 --modes periodic \
  --seeds 1 2 3 4 5 6 7 8 9 \
  --methods model_cem beam uct --output results/ctf_model_based/compare_5s
PYTHONDONTWRITEBYTECODE=1 python -m ctf.depth_cem_control \
  --calls 2000 --hosts 12 24 --mode periodic --seeds 1 2 3 4 5 6 7 8 9 \
  --output results/ctf_model_based/depth_cem_control
PYTHONDONTWRITEBYTECODE=1 python -m ctf.model_based_study \
  --calls 2000 --thinking-seconds 1 20 --hosts 12 24 --modes periodic \
  --seeds 1 2 3 4 5 6 7 8 9 --methods model_cem \
  --output results/ctf_model_based/cem_time_sweep
PYTHONDONTWRITEBYTECODE=1 python -m ctf.model_based_study \
  --calls 2000 --thinking-seconds 5 --hosts 12 24 --modes late \
  --seeds 1 2 3 4 5 6 7 8 9 --methods model_cem \
  --output results/ctf_model_based/late_5s
MPLCONFIGDIR=/private/tmp/ctf_matplotlib PYTHONDONTWRITEBYTECODE=1 \
  python -m ctf.plot_model_based --root results/ctf_model_based \
  --baseline results/ctf_call_capped
PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.test_ctf tests.test_ctf_study -q
```

Each run directory contains its exact `settings.json`, `per_seed.csv`, `summary.csv`, `success_curve.csv`, and sparse progress events. The two repeat directories have the same five-second settings for model CEM on 12 hosts. Re-running a time-capped planner can change its trajectory even with the same random seed, so the repeat CSVs are retained.
