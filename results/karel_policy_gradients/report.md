# Standard policy gradients on the fixed Karel staircase

Advantage actor–critic (A2C) had the lowest median execution count of the three RL methods and solved all ten optimizer seeds. It solved five seeds within 1,000 actual executions and nine within 2,000. The frozen copy of the same program generator solved three and five seeds at those budgets. Across paired seeds, A2C took fewer executions than the frozen control in six, the same number in two, and more in two.

| Constructor | By 1,000 executions | By 2,000 | Within 10 seconds | Median executions to first solution | Median optimizer updates by stopping |
|---|---:|---:|---:|---:|---:|
| REINFORCE | 4/10 | 7/10 | 8/10 | 1,232 | 18.5 |
| A2C | 5/10 | 9/10 | 10/10 | 1,030 | 15.5 |
| PPO-Clip | 4/10 | 7/10 | 9/10 | 1,420 | 86 |
| Frozen policy | 3/10 | 5/10 | 10/10 | 1,898 | 0 |
| Published hill climber, archived | 2/10 | 8/10 | 10/10 | 1,474 | — |
| Hill climber with partial-program model, archived | 6/10 | 8/10 | 10/10 | 942 | — |

Medians use all ten seeds. Each unfinished run had already exceeded both middle counts, so its unknown first-solution time cannot change the median. Median optimizer updates are descriptive. Each PPO batch allows four updates and each A2C or REINFORCE batch allows one. At 500 actual executions, PPO solved one seed and the other two RL methods solved zero.

A2C took fewer executions than plain hill climbing on seven of ten paired seeds. Against the previous model-guided hill climber, each method won five seeds. That earlier method retains the lower median. The data establish competitive sample efficiency for a standard RL constructor on this fixed task. Ten optimizer seeds and three unique start configurations limit what these differences establish about other starts or tasks. At 2,000 executions the 95% Wilson interval for A2C's 9/10 is 60–98%, and for PPO's or REINFORCE's 7/10 it is 40–89%. These intervals describe variation across optimizer seeds on this panel.

The long failures matter under a wall-time limit. REINFORCE timed out after 152,128 and 164,800 actual executions on seeds 2 and 7, both at best mean return 0.75. PPO timed out after 90,048 on seed 6 with a best mean return of 0.5. A median alone hides these costs. All methods used the same four real evaluations per complete candidate. The three failures account for 406,976 of the 497,776 actual executions in the new comparison.

A2C uses a learned estimate of how much return to expect from a partially written program. This value is trained on actual returns. The three RL learners here received the terminal four-start score and used no imagined robot executions. They shared the same grammar, initial actor, sampler and 10-second budget. The search logs confirm identical first batches on the same seed across all four methods. Earlier hill-climbing measurements are reused from the same benchmark and starts. Only the three RL methods and the frozen control were run in this comparison.

[Per-seed counts, timing and updates](per_seed.csv) · [Success by budget and confidence intervals](success_by_budget.csv) · [Summary](summary.csv) · [Candidate logs](runs/) · [Vector figure](comparison.pdf) · [Settings, methods and commands](../../synthesis_study/policy_search/README.md) · [Earlier baselines](../synthesis_timed/report.md)
