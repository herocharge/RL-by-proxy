# Three cold-start attempts to clear LS20 level 2

**None cleared level 2.** The three searches made 24,666 real program executions from the same original reset and took 3,350,010 real actions. Across 87 entries into level 2, every trace ended when the game returned game over on the 66th action after the first level advance. No program earned the second official reward. All searches used optimizer seed 0 and ran sequentially on one worker.

| Search | Real executions | First level-2 entry | Entries | Level-2 clears | Real actions | Search time |
|---|---:|---:|---:|---:|---:|---:|
| REINFORCE with the original grammar | 8,192 | 2,899 | 28 | 0 | 1,091,569 | 12m 26s |
| REINFORCE with the cyclic grammar | 8,192 | 2,343 | 49 | 0 | 1,089,690 | 9m 07s |
| Disagreement4 world model with the cyclic grammar | 8,282 | 1,249 | 10 | 0 | 1,168,751 | 8m 20s |

The first two searches had identical budgets and training rules. They learned from the official return and a bonus for encountering uncommon transitions in the public observations. The cyclic constructor writes an outer loop with one unconditional action and another statement in its body. All programs remain within the original DSL. This changed the behavior of the proposals. With the original grammar, 2,199 programs took at most one action. With the cyclic grammar, 33 did. That change yielded more visits to level 2 on this seed. It yielded no extra actions per visit.

The third search was chosen after seeing the first two results. It used the time left from a half-hour of search and had a different stopping budget. Its five transition predictors imagined 16 candidate programs per decision and scored them on predicted reward and disagreement over visible changes. The model found the first level-2 entry earliest of these three runs, but collected 660 actions on level 2 in total. The two direct searches collected 1,848 and 3,234. These counts describe one seed and do not estimate a method's probability of solving.

## What information reached the search?

Each search began with fresh parameters and empty experience. Each proposal was a complete program before the real execution started. It used the original four actions and 16 public change indicators. The evaluator reset to the original board every time. Each official level advance supplied one reward. All three constructors learned without earlier study data, example programs, copied routes, intermediate resets, level identifiers, coordinates, game objects or board images. The time and execution limits applied to the search as a whole. Individual real executions had no numerical action limit. The number 66 appears only in retrospective reporting.

For the two direct searches, an offline audit reconstructed all 16,384 generated programs from the seed, past official rewards and public transitions. Changing every action label and permuting all 16 sensor bits left the exploration bonuses unchanged. The proxy audit reproduced all 132,512 forecasts in pools with a real deployment and all 8,282 selections from earlier public traces. It also recovered every selected forecast after independently renaming the actions and sensor bits. The clock expired after the final pool of 16 had been scored and before a candidate from that pool entered the game. Those 16 additional forecasts were reconciled with the logged totals and incur zero real executions. No search produced a success that required a verification execution.

[Protocol and exact commands](protocol.md) · [Original-grammar audit](grammar_0/audit.json) · [Cyclic-grammar audit](cyclic_0/audit.json) · [World-model selection audit](proxy_0/choice_audit.json)

[Original-grammar traces](grammar_0/runs.jsonl.gz) · [Cyclic-grammar traces](cyclic_0/runs.jsonl.gz) · [World-model traces](proxy_0/cyclic_disagreement4_0_500s.jsonl.gz)
