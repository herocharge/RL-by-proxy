# LS20 proposal and replay ablations

The objective is to find one complete program that clears levels 1 and 2 in a single real execution from the original fixed reset. An official level advance gives +1. Every arm starts from scratch on optimizer seeds 0–4. A draw of the same program costs another real execution. Search ends at the first +2, at 4,096 real executions, or after 600 seconds per arm and seed. There is no numerical limit on real actions in a program. The normal game and interpreter termination rules still apply. Dataset collection, search, and training time are included in each search clock. Report writing, fixed-data diagnosis, and any winner verification are separate.

## Search arms

The reference uses the previous timed run's learned GRU constructor and five tabular predictors with four observation/action pairs of history. The grammar has 46 productions, embedding width 16, and configured maximum depth 4, sequence length 6, and token setting 45. Normally the constructor samples eight three-production prefixes and two complete programs per prefix. It imagines each program for up to 25 actions. Selection and REINFORCE training use predicted reward plus discounted predictor disagreement. The first 16 real selections use randomized tie order. See the [search implementation](../../synthesis_study/ls20/exploration.py) and [preceding audit](../ls20_level_two_timed/method_audit.md).

| Arm | Change from reference |
|---|---|
| Control | GRU width 32, 7,103 constructor parameters |
| GRU 64 | Width 64, 19,551 parameters |
| GRU 128 | Width 128, 62,879 parameters |
| Trace replay | After every eighth deployment, train the ensemble once on a uniformly drawn earlier whole trace from that seed. A separate random stream chooses whether each table includes the replay. Real-trace admission follows the ordinary random stream. Empty traces are eligible. |
| Pool of 32 | Sample 16 prefixes and two completions per prefix. Both ranking and constructor updates see twice as many candidates. |
| Imitate rewarded programs | Add a likelihood loss to the constructor update. Store up to 16 distinct whole programs that this seed actually executed and that earned positive return. Evict the oldest of the lowest-return programs when full. Draw up to four uniformly per update. Average their per-token negative log likelihood and multiply by 0.1. Each deployment is a fresh unrestricted grammar draw. The buffer supplies training labels only. |
| Neural world model | Swap the five count tables for five small feedforward predictors. Keep the 32-unit GRU, same information, ranking rule, imagination horizon, and real execution protocol. |

Imitation is an adaptation of priority queue training to the existing imagined-score policy gradient. Only the scalar return determines admission. The search never receives game locations, level IDs as observations, a fixed prefix, a continuation from an intermediate board, or an earlier worker's experience. [Abolafia et al., *Neural Program Synthesis with Priority Queue Training*](https://arxiv.org/abs/1801.03526) · [Experiment implementation](../../synthesis_study/ls20/proposal_ablation.py)

Each neural predictor takes five padded pairs of 16 observation bits and a four-way action, including the current pair. It has one 64-unit ReLU layer and 18 binary outputs for next observation, reward, and environment termination. Output logits start with a sensor-persistence bias and low reward/termination probabilities. Each ensemble member independently includes each real trace with probability 0.8. One Adam step (0.001) fits binary cross-entropy on up to 64 uniformly sampled transitions from an included nonempty trace. The ensemble uses majority/plurality over the five thresholded complete outcomes as in the table experiment. No experience is shared across searches. [Neural predictor](../../synthesis_study/ls20/neural_dynamics.py)

## Measures and fixed-data test

The primary measure is verified level-2 clearance and executions to first clearance. Also record time, real actions, sampled programs, imagined trajectories and actions, number of programs reaching level 2, and number of distinct nonempty action sequences issued on level 2 within each seed. Different action sequences can visit the same squares. The comparison uses the largest common execution budget reached by all unsuccessful searches. The raw-budget results retain every run, including timeouts. Report paired seed results and the denominator with every success fraction.

For the retention check, replay the **same control history** through all five diagnostic models within each seed. Reserve whole program texts by a fixed SHA-256 partition (first byte below 32). Neither those traces nor later executions of those program texts enter diagnosis training or replay. Use two fixed evaluation sets, held-out traces in the first 512 and last 512 executions. At execution 512, 2,048 and the final control checkpoint, score actual next observations on both fixed sets. Report previously seen versus unseen full four-step inputs and reward and termination errors separately. The early set tests retention. The late set tests prediction on different programs. The original control search ran normally and was unaware of this after-the-fact diagnostic split.

Fit the table and neural models with and without one historical replay per eight training traces. A fifth diagnostic model gives the neural network an extra update opportunity on the current trace at the same frequency. This separates some effects of another gradient step from those of sampling historical experience. All diagnostic models receive the same new traces. The table processes every transition in an admitted trace, and the neural predictor samples at most 64 per update. Offline diagnosis consumes zero additional real executions. [Retention analysis](../../synthesis_study/ls20/proposal_retention.py)

A subsequent fixed-data test restricted replay to a uniform draw from the previous 128 training traces, or all preceding training traces while the buffer was filling. The current trace and all held-out programs were excluded from the draw. The new table and neural predictor were initialized from scratch on each seed and followed the same training and evaluation schedule. This test consumed zero real executions. [Per-seed counts](retention_recent_128/)

To measure the proposal distribution directly, reconstruct the control and imitation constructors after 3,072 executions on each seed. If either stopped sooner, use the last completed eight-execution update for which both searches have a subsequent decision. Check archived choices during reconstruction and verify the next selected program. Freeze both constructors, use a new sampling seed, and run 512 independent unranked draws from each in the real game. Record prior-program matches, level entries, clears, and action-sequence diversity. These 5,120 diagnostic executions are accounted for separately from search and cannot update either learner. [Unranked proposal test](../../synthesis_study/ls20/proposal_probe.py)

For each successful entry in that test, compare the entire action sequence up to its first reward with the entry paths the same constructor had already executed before it was frozen. Also compare its complete sequence from reset through termination. This distinguishes a new program text, a new way of getting to the second level, and a known way of getting there followed by different actions. All three comparisons use only the saved public traces.

## Reproduction

Runs used arm64 CPU, Python 3.14.2, PyTorch 2.9.1, NumPy 2.4.0, and arcengine 0.9.3. The public game was `ls20-9607627b` (source SHA-256 `298c810da2850d557c95d92a2cbd846df29a45d7134e20888617bedf5dafcd92`). The program grammar was from revision `983905892c012a153330d805b8bff53a0f81a1c6` of `prog_policies`.

The first six arms used five independent single-threaded workers, one per seed. Each seed ran its arms sequentially in a rotated order and then ran the neural-model arm. Held-out analysis used one additional CPU process as control archives became available. Unranked tests ran only after all searches for their respective seeds had ended. Timing depends on hardware and concurrent load. From the repository root with the [pinned source and dependencies](../ls20_fixed_level/report.md#reproduction), the equivalent commands are:

```sh
py=/private/tmp/rl-proxy-ls20-venv/bin/python
game=/private/tmp/rl-proxy-ls20-download/ls20.py
grammar=/private/tmp/rl-proxy-karel-published
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/rl-proxy-ls20-mpl
"$py" -m synthesis_study.ls20.proposal_ablation --source "$game" --upstream "$grammar" \
  --seeds 0 1 2 3 4 --cap 4096 --seconds 600 --workers 5 \
  --variants control gru64 gru128 trace_replay pool32 rewarded_programs
"$py" -m synthesis_study.ls20.proposal_ablation --source "$game" --upstream "$grammar" \
  --seeds 0 1 2 3 4 --cap 4096 --seconds 600 --workers 5 --variants neural_model
"$py" -m synthesis_study.ls20.proposal_retention --seeds 0 1 2 3 4
"$py" -m synthesis_study.ls20.proposal_retention --recent-window 128 --seeds 0 1 2 3 4
"$py" -m synthesis_study.ls20.proposal_probe --source "$game" --upstream "$grammar" --seeds 0 1 2 3 4
"$py" -m synthesis_study.ls20.proposal_summary --source "$game" --upstream "$grammar"
"$py" -m synthesis_study.ls20.proposal_figures
"$py" -m unittest discover -s tests -p 'test_ls20*.py'
```
