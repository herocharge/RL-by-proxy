# Ten minutes on one LS20 seed

The follow-up audit reconstructs the candidate choices, explains what four-step memory retains, and measures prediction error through this run. [Method audit and world-model learning curve](method_audit.md)

**The search executed 8,657 programs. Twenty-three cleared level 1, and zero cleared level 2.** The best return was +1. Twelve of the 23 entries occurred in the final minute. The run took 1,033,708 real actions, including 1,431 on level 2. Of the 23 programs that reached level 2, 20 received game over after precisely 66 actions there. The other three finished their instructions after 15, 48, and 48 actions there.

**What changed when programs could run longer?** Two programs first entered level 2 after action 100, at actions 121 and 126. Across the actual programs sampled, 377,462 actions occurred past the old cutoff, and 352 of those were on level 2. For an equal-execution comparison, at execution 8,192 the uncapped search had reached level 2 **20 times** and taken **1,251 actions** there. The earlier capped search on this seed had **39 entries** and **2,030 actions** there. Allowing longer programs made some individual attempts possible. It also changed the traces used for training, so the two searches subsequently generated different programs. This is one deliberately selected seed.

Two examples show the difference between time spent acting and progress toward the objective:

- **Execution 1,875, at 2m 32s.** The first program to reach level 2 used nested repeat loops with a fixed sequence of movements. It cleared level 1 on action 85 and received game over on action 151. The viewer opens two actions before the level transition.
- **Execution 2,230, at 3m 11s.** The longest program stayed on level 1 for all 20,054 actions. The screen last changed on action 92. The remaining 19,962 actions produced the same visible screen until the interpreter stopped the loop. This program is the first example in the 3–4 minute interval.

| Search time | Real executions | Reached level 2 | Actions on level 2 |
|---|---:|---:|---:|
| 0–1 min | 755 | 0 | 0 |
| 1–2 min | 470 | 0 | 0 |
| 2–3 min | 1,004 | 1 | 66 |
| 3–4 min | 811 | 3 | 198 |
| 4–5 min | 226 | 0 | 0 |
| 5–6 min | 1,118 | 4 | 264 |
| 6–7 min | 1,272 | 1 | 66 |
| 7–8 min | 696 | 0 | 0 |
| 8–9 min | 1,056 | 2 | 81 |
| 9–10 min | 1,249 | 12 | 756 |

Search lasted 600.001 seconds. The final execution is included in the count and was interrupted after 16 real actions. The model imagined 138,512 program trajectories with 2,720,219 imagined actions. We subsequently replayed 20 distinct selected executions with 41,901 real actions to capture the screens. All 20 reproduced their complete archived traces. Those replays were separate from search and training. [Search accounting](disagreement4_4_600s.json)

## What counted as progress?

Every candidate was a complete program. Each ran from the same original level-1 reset. Clearing level 1 earned +1 and the same program continued on level 2. Clearing level 2 in that execution was the search objective. An action on level 2 means an action issued *after* the first level transition. A long stay on level 2 can include repeated moves and collisions.

We chose the learned constructor with four-step world-model memory because it reached level 2 most frequently in the [previous comparison](../ls20_level_two_scale/report.md), 280 times across ten seeds. All six methods tied on level-2 clears. We chose seed 4 because it had the most entries among those searches. Its constructor, world model, and optimizer all started from scratch. The only external reward was the game's level-completion signal.

The search ran on one worker with one PyTorch compute thread and one interop thread. The 600-second budget included constructing programs, scoring them in imagination, executing them in the real game, and learning. It imposed no numerical limit on real program executions or real actions per program. The game could end, the program could finish, or the interpreter could stop a loop. We kept its existing protection against looping without taking an action and its guard at 10,000 sensor queries per execution. Search also stopped at the first two-level solution or the deadline. Archiving and reconstructing the replays took place outside the search budget.

The constructor and the imagination settings matched the previous method. It drew eight three-choice prefixes, made two completions per prefix, and imagined each complete program for up to 25 actions. Five empirical transition models used up to four preceding observation/action pairs. The score combined predicted level rewards with discounted disagreement about the next observation. The first 16 real executions used random tie-breaking for selection. Subsequent selections favored the prefix with the highest mean score across its two completions, then its higher-scoring completion. Each real trace trained the world model, and the imagined scores trained the constructor.

## How to read the replays

Choose a minute and a program in the [saved replay viewer](intermediate_replays.html). **First** shows the first execution recorded in that minute. **Most level-2 actions** selects the program that took the most real actions after entering level 2. For ties, prefer a program that entered level 2, then an example distinct from the first, then the earliest execution. When no program entered level 2, both examples show level 1. The viewer also includes the first level-2 entry and the longest execution. The action slider includes reset at action zero. **Jump to level 2** shows the actual screen produced by the rewarding action.

Minutes use elapsed search time at the end of each real evaluation. The [minute counts](minutes.csv) cover every execution, including short, repeated, and unrewarded programs. The [full archive](disagreement4_4_600s.jsonl.gz) contains each program, its real observation/action/reward trace, model scores, and time. The [sample data](samples.json) store the program, action sequence, terminal reason, and every displayed screen for the selected examples. These screens come from deterministic diagnostic replays after training. The world model trained on the changed-color observations, actions, rewards and terminal flags recorded during search.

## Reproduction

From the repository root, using the pinned game and grammar from the [preceding study](../ls20_level_two/report.md):

```sh
py=/private/tmp/rl-proxy-ls20-venv/bin/python
game=/private/tmp/rl-proxy-ls20-download/ls20.py
grammar=/private/tmp/rl-proxy-karel-published
out=results/ls20_level_two_timed
fragment=/Users/herocharge/.codex/visualizations/2026/11/30/01a22d2e-54a0-7fa1-b7a8-745de18dec97/ls20-timed-progress.html
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$py" -m synthesis_study.ls20.timed_level_two --source "$game" --upstream "$grammar" --seed 4 --seconds 600
"$py" -m synthesis_study.ls20.timed_replays "$out/disagreement4_4_600s.json" \
  --source "$game" --upstream "$grammar" --fragment "$fragment"
python3 /Users/herocharge/.codex/plugins/cache/openai-curated-remote/visualize/1.0.109/skills/visualize/scripts/render.py \
  "$fragment" "$out/intermediate_replays.html"
```

The machine's execution speed determines how many programs fit into 600 seconds. The archived traces and minute counts describe this particular run.
