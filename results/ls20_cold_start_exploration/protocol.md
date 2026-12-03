# Cold-start LS20 level-2 attempt

Use the original LS20 reset and evaluator. A solution is one complete DSL program that earns two official level advances in a single real execution. Run each search independently on seed 0, with one worker. Stop each arm after 8,192 executions or 900 seconds. Stop the attempt on a verified solution. Count all resets used to evaluate programs, including repeated programs and any verification. The wall clock is the only external limit on real actions.

Both arms use the existing 32-unit grammar GRU and its optimizer. Sample 28 complete programs from the current constructor and four independently from its frozen initial distribution per batch. Deploy all candidates. Update the current constructor with REINFORCE on the 28 on-policy samples using the mean of the other 27 returns as the baseline. Use the previous study's entropy coefficient, learning rate and grammar limits. The first arm uses the original grammar prior. The second forces an outer loop with the largest positive DSL integer and one unconditional action followed by an ordinary generated statement in its body. Each action and boolean sensor retains its original symmetric prior. This narrows the distribution over existing programs and introduces no new language feature.

The training return is the actual sum of official rewards plus a count-based exploration bonus. For each distinct transition in a trace, use the preceding public observation/action pair, current observation, action and next observation as its key. Sum one divided by the square root of one plus the number of earlier executions in which each key appeared. Turn that sum S into a bonus of 0.5 S / (4 + S). Freeze the counts throughout each batch and update them after scoring. Identical transitions within an execution earn the bonus only once. Debug displays, board frames, progress on either individual level and episode termination reasons are unavailable to the constructor. Training starts from scratch with no historical data, stored routes or program imitation. Frozen exploration samples contribute to counts only.

Save all programs, traces, exploration scores, official outcomes and stop reasons. Check every trace against the recorded official return. A claimed success requires an additional, separately counted replay of exactly the same DSL text from reset, reproducing the original reward and observation/action trace.

## Commands

Run from the repository root using the pinned game and grammar installations. The two searches run sequentially and each uses a fresh output folder. If the first produces a verified solution, the second search is unnecessary.

```sh
export MPLCONFIGDIR=/private/tmp/rl-proxy-ls20-mpl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=/private/tmp/rl-proxy-ls20-venv/bin/python
game=/private/tmp/rl-proxy-ls20-download/ls20.py
grammar=/private/tmp/rl-proxy-karel-published
out=results/ls20_cold_start_exploration
"$py" -m synthesis_study.ls20.cold_start_search --source "$game" --upstream "$grammar" --out "$out" --arm grammar
"$py" -m synthesis_study.ls20.cold_start_search --source "$game" --upstream "$grammar" --out "$out" --arm cyclic
"$py" -m synthesis_study.ls20.cold_start_audit "$out/grammar_0" --upstream "$grammar"
"$py" -m synthesis_study.ls20.cold_start_audit "$out/cyclic_0" --upstream "$grammar"
```

The audits use zero game executions. They regenerate the complete proposal batches from seed 0, recompute the exploration bonus after renaming every action and sensor bit, reconstruct the policy updates, and compare the generated program text to every deployment in the corresponding archive.

## Separate world-model follow-up

After both direct searches ended, their combined search time was 1,293.4 seconds. Allocate a further 500 seconds to one cold-start seed-0 search using the existing disagreement4 world model and the cyclic grammar. This is a follow-up selected after the direct results, outside the initial two-arm comparison. Use one worker, no real action or execution cap, 16 candidates, the original 25-action imagination horizon and the existing score and updates. All five transition tables and the constructor start empty or freshly initialized. No direct-search data are passed to this run. The three structural choices forced by the cyclic grammar occupy the original three-choice shared prefix, so siblings share no learned choice by construction. Require the same separate fresh-reset verification for a success.

```sh
"$py" -m synthesis_study.ls20.timed_level_two --source "$game" --upstream "$grammar" \
  --seed 0 --seconds 500 --cyclic-grammar --stream-traces --out "$out/proxy_0"
"$py" -m synthesis_study.ls20.audit_timed_choices \
  "$out/proxy_0/cyclic_disagreement4_0_500s.json" --upstream "$grammar"
```
