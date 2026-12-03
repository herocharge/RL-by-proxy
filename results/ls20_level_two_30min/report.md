# A longer disagreement4 search on LS20 level 2

**No program took a 67th action on level 2, and none cleared it.** In 30 minutes, the unchanged method executed 30,688 programs from reset and took 2,284,363 real actions. Of the 44 programs that entered level 2, 33 got game over on exactly their 66th action there. The other 11 finished their instructions after 1–60 actions. Together they supplied 2,534 real actions on the second board. [Every level-2 visit](level2_entries.csv)

The first entry, execution **1,875**, crossed onto level 2 on real action 85 and got game over on real action 151. The last entry, execution **11,958** at **12m 18s**, crossed on action 40 and finished its instructions 45 actions later. **All 18,730 subsequent programs ended on level 1.** The extra time initially produced more visits to level 2, then stopped producing even those. This one seed supplies no estimate of how many executions a different seed would need to clear the board.

The action budget did not cause the repeated 66-action endings. Every one of those terminal records came from the game. On level 1, one program issued 179,964 real actions before the interpreter stopped it. Only six of those actions changed any visible color. The final execution was still on level 1 when the wall clock interrupted it after 144,535 actions. Its partial trace and its execution are included in the totals.

We checked each selected candidate index against the original seeded selection rule and reconciled all entries, episode endings and official rewards with the complete trace archive. The programs, choices, forecasts and real traces for the first 8,656 completed executions matched the old run. The old interrupted execution, number 8,657, matched through its recorded prefix. The two runs therefore share their opening history. [Earlier ten-minute results](../ls20_level_two_timed/report.md)

An offline check recovered all 16 candidates at every decision. It identified a missed level-2 entry at execution 12,156 and measured how often the constructor proposed programs that stopped after one action or earlier. [Why the level-2 visits stopped](stall_diagnosis/report.md)

## Setup and trace sampling

This is one cold-start search on optimizer seed 4, the seed of the earlier ten-minute run. All programs start at the original LS20 reset. The search has one worker, one PyTorch compute thread and one interop thread. It stops at the first program that clears the first two levels in the same execution or after 1,800 seconds of search. There is no numerical cap on real executions or real actions. Ordinary game-over, end-of-program and interpreter stop conditions still apply. The seed was originally selected for how often it reached level 2, so this run describes one search history.

The learned constructor, five tabular transition predictors with four observation/action pairs of history, 16 candidates, 25-action imagination horizon, scoring and training rules are the same as in the [earlier run](../ls20_level_two_timed/report.md). Each official level advance supplies +1. The monitoring code reads outcomes only after the program has executed. The 66-action comparison never enters the constructor, the world model or candidate selection. Logging time counts toward the search budget.

A level-2 action is any action **after** the first +1, including the action that earns the second +1 if a program succeeds. Passing the old game-over point means taking at least 67 actions on level 2. Only the game's second +1 establishes a clear. Elapsed times in the entry table are measured when the real evaluation ends. The full trace of each program includes its text, real observation/action/reward transitions, model forecasts, selected slot, constructor update count and terminal reason.

[Every visit to level 2](level2_entries.csv) · [All executed programs and traces](disagreement4_4_1800s.jsonl.gz) · [Five-minute intervals](intervals_5min.csv) · [Sampled screen replays](intermediate_replays.html) · [Search totals](disagreement4_4_1800s.json)

The viewer includes the first program and the program with the most level-2 actions from each five-minute interval. When all programs in an interval stayed on level 1, the second sample is the earliest different execution. Twelve diagnostic replays after training reproduced the saved traces and used 30,621 real game actions. These are separate from the 30,688 search executions. The initial view shows execution 1,875 reaching game over on its 66th action on level 2.

## Reproduction

Run from the repository root with the pinned game, grammar and interpreter. The search streams completed gzip members and a table of every level-2 visit. Use a fresh output directory for a new run. The replay command runs after search and verifies the selected real traces while capturing public game frames.

```sh
export MPLCONFIGDIR=/private/tmp/rl-proxy-ls20-mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=/private/tmp/rl-proxy-ls20-venv/bin/python
game=/private/tmp/rl-proxy-ls20-download/ls20.py
grammar=/private/tmp/rl-proxy-karel-published
out=results/ls20_level_two_30min
fragment=/Users/herocharge/.codex/visualizations/2026/11/30/01a22d2e-54a0-7fa1-b7a8-745de18dec97/ls20-level-two-long-run.html
"$py" -m synthesis_study.ls20.timed_level_two --source "$game" --upstream "$grammar" \
  --seed 4 --seconds 1800 --stream-traces --out "$out"
"$py" -m synthesis_study.ls20.timed_replays "$out/disagreement4_4_1800s.json" \
  --source "$game" --upstream "$grammar" --interval 5 --level2-checkpoint 66 --fragment "$fragment"
python3 /Users/herocharge/.codex/plugins/cache/openai-curated-remote/visualize/1.0.109/skills/visualize/scripts/render.py \
  "$fragment" "$out/intermediate_replays.html"
```
