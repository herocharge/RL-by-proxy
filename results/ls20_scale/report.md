# What goes wrong in imagination, and what changes with a larger execution budget?

We followed the same four LS20 constructors from the 512-execution study on one fixed level and starting screen. The primary outcome is the first program that the game accepts as completing level 1. Each seed starts from scratch. Every deployed program, including a duplicate or an immediate stop, costs one execution.

## More executions changed the comparison

| Constructor and selection rule | Solved by 512 | Solved by 1,024 | Solved by 2,048 | 95% interval at 2,048 | Total real executions |
|---|---:|---:|---:|---:|---:|
| Random selection | 0/10 | 0/10 | 0/10 | 0–27.8% | 20,480 |
| Favor longer imagined runs | 0/10 | 2/10 | 2/10 | 5.7–51.0% | 18,166 |
| Frozen constructor, favor disagreement | 0/10 | 1/10 | 1/10 | 1.8–40.4% | 19,245 |
| Learned constructor, favor disagreement | 0/10 | 3/10 | **7/10** | 39.7–89.2% | 14,558 |

The learned constructor had the highest observed solve rate. Its seven first solutions occurred at executions **744, 747, 783, 1,116, 1,521, 1,597 and 1,906**. Half of all ten seeds had solved by execution 1,521. The three remaining seeds exhausted the budget. Both length-control successes occurred on seeds the learned constructor also solved, as did the frozen constructor's single success. The intervals are two-sided Wilson intervals over optimizer seeds for this one level. We scaled the number of real executions available to search and learn. Model capacity and imagination per deployment were fixed. [Budget curve](summary.csv) · [Winning programs](winners.csv)

By 512 executions, **all ten** learned-constructor seeds had acquired a matching key at least once, but none had entered the exit corridor carrying it. By 2,048, eight seeds had reached that corridor with the matching key, and seven had finished. For comparison, all ten random-selection seeds eventually got the matching key, but none entered the corridor with it. The distinction here is getting the key **and then** navigating with it. The winning program in six of the seven learned runs would have lost to another candidate index under length scoring at that same decision. The seeded random tie order would have selected a different index in all seven. These are comparisons within an already generated pool and do not measure the outcomes of alternative training histories.

The two disagreement arms directly compare a learned and a frozen generator under the same selection rule. The length control uses a frozen generator, so the experiment leaves open how a learned generator trained for length would perform.

## What the model got wrong

For the learned constructor, the decision-time model reproduced all five action/observation pairs in **48.7%** of deployments lasting at least five actions. At ten actions this fell to **21.3%**, and at 25 actions to **6.7%** (545 of 8,195). Yet it predicted the first 25 **actions alone** correctly in **92.2%** of those same 8,195 deployments. The programs often continued with the same movement commands even after the game's color changes differed from the prediction. An error in one sensor bit breaks an exact trace match. These observations do not reveal which bits the constructor needed to model more accurately for solving.

On **each of the seven winning learned programs**, the model correctly anticipated the movement commands up to the shorter of the real execution and 25 actions. On every one, its sensor forecast was already wrong within the first eight actions. The model had seen exclusively zero task rewards at decision time. It selected these experiments without forecasting a win.

## How we separated prediction errors from the choice of objective

Of **320 sampled decisions**, just 18 contained any candidate that got the matching key. There were 19 such candidates in 5,120 executions of the alternatives. The original disagreement ranking picked one in **7** decisions. Scoring exactly the same alternatives on the **true traces** picked one in **11**. Random selection with the same tie order picked one in **1** (1.19 expected under uniform sampling). Correcting the traces recovered five key matches and lost one. It changed the chosen candidate index in 95 of 320 decisions.

This result identifies three different limitations. First, dynamics errors did change choices and sometimes cost a matching key. Second, even with the true traces the disagreement rule missed the available matching key in seven of the 18 pools. Third, **none of the 5,120 alternatives solved the level or entered the exit corridor with the matching key**. Even selecting the best candidate with hindsight could not have produced a solve in those sampled pools. Disagreement favored the matching-key milestone more often than the random draw. The observations give stronger evidence for an imperfect exploration objective than for one that systematically steers away from the goal.

**Replay the model as it was when the constructor chose a program.** For every real deployment, we restored the seed's ensemble from earlier traces only, ran the selected program in imagination, and verified that its score and imagined length matched the original search log. We compared the first 1, 5, 10 and 25 predicted action/observation pairs with the real sequence. A reading is the exact set of colors whose pixels changed. At each horizon, the denominator includes every deployment that actually took that many actions. An imagined program stopping early counts as an error. The model cannot predict a map position directly. It predicts the sensors on which the program can branch. [Per-seed checkpoint diagnostics](per_seed_checkpoints.csv)

**Use the same programs and change only the trace used for scoring.** We sampled 32 decisions per seed from the learned constructor's original 512-execution histories. Four came from each block of 64 decisions, excluding the first 16 warm-up executions. For each sampled decision, we reconstructed all eight partial programs and both completions of each. We verified the archived deployed program and all 16 original scores and imagined lengths. Then we ran all 16 candidates in independent copies of the game, leaving the constructor and ensemble frozen.

We scored each alternative again using its real action and observation history, with the same pre-decision ensemble, disagreement formula, discount, 25-action horizon, repeated-context rule, partial-program averaging and tie order. This changes where we evaluate disagreement while preserving how we choose a program. It supplies neither goal information nor the real reward to the ranking rule. The only outcomes used for *judging* the alternatives were the official success flag and visible screen landmarks. These 5,120 diagnostic executions never entered training. This comparison measures the immediate choice at those decisions. Following a different choice would change later training data, so it cannot estimate a whole search under perfect dynamics. [Candidate-level logs](decision_audit/) · [Paired decisions](decision_audit.csv)

**Record progress from the public screen.** A program gets a matching key when the 3-by-3 pattern in the lower-left display matches the exit pattern from the reset frame. We also recorded reaching the narrow exit corridor with that key, within two grid moves of the door. The grid position comes from the moving avatar's orange strip. When the game transitions to the next level on success, we mark the final first-level position at the exit. The logger passes game frames through unchanged. These positions, pattern comparisons and distances never enter selection or model training. One separate check reproduced the 15-action reference solution and confirmed that the display matched on action 8. Several different routes can earn either milestone. [Screen recorder](../../synthesis_study/ls20/scale.py)

## Reading the replays

Each selected program starts from the same square. The switch in the left room changes the carried pattern. The exit is at the top of the narrow corridor. Dashed segments show movement with a different pattern, and solid segments show movement with a matching pattern. Repeated movements can overlap. A program can also issue a movement action while remaining on the same square.

![Three programs from learned-constructor seed 3](maze_progress.png)

The replay data cover all 40 searches. Within each search we kept the first and final program, one reproducibly sampled program per occupied budget interval, and the first program to improve the closest observed distance to the exit with a matching key. The examples labeled as milestones are deliberately selected. A later milestone is a different program and can reach its milestone along a different route. The model indicators compare its original free-running predictions with the real sensor readings at the same action index. [Replay data](maze_samples.json)

For learned seed 3, execution 101 got the correct pattern but came no closer than six grid moves measured by Manhattan distance while carrying it. Execution 549 reduced that distance to four. Execution 747 completed the level in 26 movements. Its model predicted the same first 25 commands, but the fifth sensor reading already differed from the actual reading.

## Execution accounting

The recorded 40 searches used **72,449 real executions** and reproduced every saved event, candidate score and choice through the first 512 deployments of each run. Those 20,480 repeated prefix executions are included. The counterfactual audit used **5,120 additional real executions**, kept out of training. The reference-route instrumentation check used one. Five initial scale jobs also ran before a file-format check compared in-memory tuples directly against JSON arrays and rejected the results. We fixed the check, repeated those jobs from scratch and charged their **7,704** earlier executions separately, based on the deterministic reruns. The total for this follow-up is **85,274**. The replays, prediction checks and summary reconstruction used archived data afterwards. No missing avatar frames were observed.

## Reproduction

Use the pinned LS20 engine and upstream grammar from the [original experiment](../ls20_fixed_level/report.md#reproduction). The new comparison raises the maximum number of real executions per seed from 512 to 2,048. The real action horizon is still 100, the imagination horizon is 25, and each deployment gets the same 16 imagined completions. We chose doublings to measure a budget curve. The final cap is a resource limit. No winner was used to tune it. We ran the scale commands in five concurrent workers with seed pairs `0 5`, `1 6`, `2 7`, `3 8`, and `4 9`. Two other workers handled the even and odd diagnostic seeds. These sequential equivalents use the same seeds and choices.

```sh
ls20_source=/private/tmp/rl-proxy-ls20-download/ls20.py
hc_source=/private/tmp/rl-proxy-karel-published
python -m synthesis_study.ls20.scale --source "$ls20_source" --upstream "$hc_source"
python -m synthesis_study.ls20.trace_diagnosis --source "$ls20_source" --upstream "$hc_source"
python -m synthesis_study.ls20.scale_summary --upstream "$hc_source" --aggregate
python -m synthesis_study.ls20.maze_replays --source "$ls20_source" --upstream "$hc_source"
```
