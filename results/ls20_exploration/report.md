# Exploring LS20 with a world model and a program constructor

We asked whether a constructor can spend fewer real executions finding its first successful program when it can test partial programs against a world model and seek informative experiments. The earlier policy-gradient constructors saw only terminal returns. The earlier model-guided hill climbers predicted the observations but ranked candidates solely by predicted task reward. Their rankings tied before the first success. [Original seven-method comparison](../ls20_fixed_level/report.md)

## What happened

**All four methods solved 0 of 10 seeds by 512 real executions.** The success fractions were zero at 100, 250, 500 and 512 executions. The two-sided 95% Wilson interval at each cutoff is 0–27.8% for each method on this fixed level. All 40 runs used the full budget and achieved a best game return of zero. The original seven constructors also solved zero seeds at this budget. No first-solution execution count was observed. [Per-seed results](per_seed.csv) · [Programs, traces and imagined candidate scores](runs/)

| Method | Real executions | Real actions | Distinct action sequences per seed | Distinct observed transitions per seed | Median seconds per seed |
|---|---:|---:|---:|---:|---:|
| Random selection | 5,120 | 37,886 | 120.2 | 55.9 | 7.54 |
| Favor longer imagined executions | 5,120 | 262,887 | 393.9 | 86.7 | 15.85 |
| Frozen constructor, favor disagreement | 5,120 | 111,735 | 269.1 | 76.3 | 9.96 |
| Learned constructor, favor disagreement | 5,120 | 130,337 | 305.1 | 84.0 | 11.23 |

Each distinct action sequence counts once within its seed. An observed transition is a distinct combination of previous sensor reading, action and next sensor reading. Different locations can produce identical sensor readings. The two diversity columns are means across seeds. Each arm performed 81,920 imagined executions across its ten seeds.

The learned constructor produced more distinct real action sequences than random selection on all ten seeds and more than the frozen disagreement constructor on nine. After warm-up, using disagreement changed the selected candidate index relative to random tie order in 2,515 of 4,960 decisions for the frozen constructor and 2,971 for the learned constructor. The earlier reward-only model had changed no rankings. The length control produced the most distinct sequences on all ten seeds. It took about twice as many movement actions as the learned constructor to reach a similar number of distinct observable transitions, with the same real execution budget.

## How accurate was the imagination?

After search, we reconstructed each final ensemble from its own real traces. For each seed, all four ensembles saw the same test programs from the earlier frozen generator's archive. We kept nonempty traces, removed duplicate program texts within a seed, and excluded every text that any of the four methods had actually deployed in that seed. The 2,514 remaining programs can still share behaviors with training programs on this fixed board. This diagnostic used zero additional game executions. [Offline evaluation and accounting checks](../../synthesis_study/ls20/exploration_summary.py)

| Training data collected by | Exact next sensor reading given real history (35,851 steps) | Exact first five actions **and** sensor readings in imagination (696 eligible programs) |
|---|---:|---:|
| Random selection | 86.1% | 65.5% |
| Favor longer executions | 91.5% | 56.6% |
| Frozen disagreement constructor | 91.4% | 65.9% |
| Learned disagreement constructor | 90.7% | 59.5% |

The learned constructor's data improved one-step accuracy over random selection on this probe. Its final model reproduced fewer full five-step prefixes. In the latter test, each imagined action and branch depends on the model's previous predictions. The constructor gets to plan up to 25 steps ahead, so one-step accuracy alone gives an incomplete picture of the predictions it relies on.

**Interpretation.** Imagined partial-program scores supplied a training signal before any success and changed which real experiments the constructor chose. They increased behavioral diversity over random selection. The control that simply favored longer programs achieved even higher diversity. None of those differences translated to fewer real executions to first success at the tested budget. The learned-versus-frozen comparison measures the combined constructor update, including entropy regularization. It does not isolate the contribution of assigning different credit to the prefix and continuation.

## What happens between two real executions

1. **Learn the dynamics from real traces.** Five predictors learn the next set of changed colors, reward and termination from the current 16 color-change bits, a proposed action and up to two preceding observation/action pairs. Each predictor independently includes each whole real execution with probability 0.8, starting with empty tables. It chooses the most common recorded outcome, shortening the history when a context is missing. If it has never seen that observation/action pair, it uses the most common outcome for the action alone. With no experience of that action it predicts an unchanged observation, zero reward and continued play.
2. **Write a partial program and try two continuations.** For each real execution the constructor samples eight groups of grammar choices. Within each group, two programs share their first three grammar choices, then fill the remaining slots independently. If those three choices already finish the program, both completions are identical. The grammar, its limits, four actions and 16 Boolean sensors are the same as in the earlier study.
3. **Imagine the executions.** Each candidate starts with the real reset sensor reading (all false) in the model. It branches on predicted observations for up to 25 actions. The most frequent predicted outcome across the five members drives the next imagined step. The exploration bonus at a step is the mean fraction of sensor bits on which two ensemble members differ, averaged over the ten distinct pairs. The constructor adds those bonuses with a 0.97 discount and counts each identical history/observation/action context once per imagined execution. Predicted game rewards also enter the score. Until a seed's first solution, every real training reward is zero.
4. **Select and run one program.** The disagreement-guided constructor chooses the partial program with the highest mean score across its two completions, then executes the higher-scoring completion on the actual game. Ties use a seeded random order. The model learns from this execution before scoring candidates for the next deployment. The first 16 deployments use random selection for all arms.
5. **Update the learned constructor.** After warm-up, the learned constructor takes one REINFORCE update per batch of eight deployments, using scores from all 128 imagined candidates. For a choice in the shared prefix, its weight is its group's mean score minus the mean of the other seven groups. For a choice in a continuation, its weight is its completion's score minus its sibling's. This lets the constructor update from alternatives it never deploys. The frozen constructor uses the same scoring and selection with fixed grammar probabilities. In both cases, proposals for eight deployments are sampled together before their sequential evaluation.

This borrows Plan2Explore's idea of planning for predicted disagreement. This implementation uses categorical transition tables, program completions and grammar-level REINFORCE. The original used neural dynamics and planned in a learned latent space. [Sekar et al., *Planning to Explore via Self-Supervised World Models*](https://proceedings.mlr.press/v119/sekar20a.html) · [World model](../../synthesis_study/ls20/exploration_model.py) · [Constructor and selection](../../synthesis_study/ls20/exploration.py)

## Comparison protocol

Each of the four methods starts from scratch on the official first level of `ls20-9607627b`. Every candidate receives a fresh instance with the same reset screen. We used seeds 0–9, a maximum of 512 actual program executions per seed, a 100-action real horizon and the engine's first-level completion flag. A repeated program or a program that performs zero actions still costs one execution. All search, model fitting and scoring ran locally. No archived programs, demonstrations or outcomes entered candidate selection.

The **random control** builds the same alternatives and ignores their scores. The **length control** uses their predicted action counts in place of disagreement. Both have the frozen constructor. This gives the methods the same number of imagined candidates per deployment, including in warm-up. Each seed can use up to 8,192 imagined executions. We record their steps and wall time separately. The learned actor uses a GRU of width 32, embedding size 16, Adam at 0.001, entropy weight 0.001 and gradient-norm cap 0.5. Search stops immediately when a deployed program solves. [Generator and update settings](../../synthesis_study/policy_search/settings.json)

## Reproduction

We used the Python 3.14.2 environment and pinned game and upstream grammar from the original LS20 study. The following commands assume its setup and run from the repository root. Five concurrent workers handled two seeds each, with one PyTorch CPU thread per worker. The per-seed wall times include proposal generation, imagination, policy updates and game executions. The separate thinking-time column measures the simulated candidate executions only. [Dependency versions and source download](../ls20_fixed_level/report.md#reproduction)

```sh
ls20_source=/private/tmp/rl-proxy-ls20-download/ls20.py
hc_source=/private/tmp/rl-proxy-karel-published
python -m synthesis_study.ls20.exploration --source "$ls20_source" --upstream "$hc_source" --seeds 0 5 &
python -m synthesis_study.ls20.exploration --source "$ls20_source" --upstream "$hc_source" --seeds 1 6 &
python -m synthesis_study.ls20.exploration --source "$ls20_source" --upstream "$hc_source" --seeds 2 7 &
python -m synthesis_study.ls20.exploration --source "$ls20_source" --upstream "$hc_source" --seeds 3 8 &
python -m synthesis_study.ls20.exploration --source "$ls20_source" --upstream "$hc_source" --seeds 4 9 &
wait
python -m synthesis_study.ls20.exploration_summary --upstream "$hc_source"
```
