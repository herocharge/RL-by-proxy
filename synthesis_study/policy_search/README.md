# Policy-gradient constructors for Karel

The RL action is a grammar expansion. The policy builds a complete program from an empty tree, one production at a time in preorder. Karel then executes the program from starts 0, 1, 2 and 3. All four returns count equally, including the duplicate initial configuration. The program's four-start mean is the only task reward supplied to the constructor, at its final construction step. Reaching the original goal on all four starts ends search. Every actual start counts, including training and repeated programs.

All policies use a 16-dimensional production embedding, a single 32-unit GRU and a categorical actor over the productions. Only legal expansions have positive probability. The grammar mask uses upstream child types, legal productions, depth four, sequence length six and at most 45 serialized tokens. A terminal choice includes its value, e.g. one specific action or repeat count. Initialization combines the upstream production and terminal probabilities with a zero-initialized actor head. The frozen control samples this starting distribution throughout. A2C and PPO use the same GRU and a linear value head. The policy observes its own preceding productions and the set of legal choices. It receives task feedback after evaluating the complete program.

| Method | Update |
|---|---|
| REINFORCE | Use the final real return for each production, subtracting an exponential moving average from previous batches (decay 0.95, initial baseline zero). |
| Advantage actor–critic (A2C) | Synchronous actor and critic. Use generalized advantage estimation with discount 1 and lambda 0.95. Fit the critic to the advantage plus the sampled prefix value. One full-batch update. |
| PPO-Clip | Same advantage estimates and value targets, fixed during the update. Clip each production's probability ratio to 0.8–1.2 in the clipped surrogate. Four full-batch optimization epochs per rollout batch. |
| Frozen policy | Same initialized generator and sampler, zero updates. |

All three learners use Adam at 0.001, entropy coefficient 0.001 and gradient norm clipping at 0.5. Value loss weight is 0.5. Losses average over active production choices, excluding padding. Advantages are used in their original scale. A batch contains 16 complete programs under the current policy. Each batch is sampled before any of its programs are evaluated. Search stops at the first verified solution, so sampled but undeployed suffixes of a batch use zero executions. The GRU weights and optimizer are reset for every method and seed. These are direct PyTorch implementations of the published update rules. The grammar interface and hyperparameters are shared pilot choices and were set before inspecting the Karel outcomes. [Williams, REINFORCE](https://doi.org/10.1007/BF00992696) · [Mnih et al., advantage actor–critic](https://proceedings.mlr.press/v48/mniha16.html) · [Schulman et al., GAE](https://arxiv.org/abs/1506.02438) · [Schulman et al., PPO](https://arxiv.org/abs/1707.06347)

## Timing and reproduction

Use the pinned upstream revision and Python environment from the [synthesis study setup](../README.md). Search has ten seconds per seed, with no execution cap. Policy sampling, training and real evaluation are timed. Imports, task and network setup, synthetic tensor warm-up and disk writes are outside the timer. A four-start evaluation or optimizer step already admitted can finish after the deadline. The report includes elapsed time, complete batches, optimizer updates, sampled programs, executed programs and repeats. Four concurrent CPU workers use one PyTorch thread each, rotating methods by seed. A machine with different throughput can reach a different number of deployments by the deadline.

```sh
source /private/tmp/rl-proxy-sokoban-venv/bin/activate
export MPLCONFIGDIR=/private/tmp/rl-proxy-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for worker in 0 1 2 3; do
    python -m synthesis_study.policy_search.study --upstream /private/tmp/rl-proxy-karel-published --worker "$worker" &
done
wait
python -m synthesis_study.policy_search.report
```

Each worker writes its own summary and one compressed log per seed and method. The reporting command checks all individual rewards, actual counts, first successes and common initial batches. It regenerates the combined tables and figure without deploying a program. [Settings](settings.json) · [Results](../../results/karel_policy_gradients/report.md)
