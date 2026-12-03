# Where did the LS20 searches get stuck?

Across 61,440 real executions, 34 programs cleared the first board and took actions on level 2. None earned the second reward. These 34 executions supplied **2,096 level-2 actions out of 6,462,540 real actions (0.032%)**. The action that earned the first reward belongs to level 1. We start counting level-2 experience on the following action.

| World-model replay | Entries in 20,480 executions | Seeds with an entry | Real actions on level 2 | Share of real actions | First reward at real action | Entries inside 25 actions |
|---|---:|---:|---:|---:|---:|---:|
| None | 6 | 3/5 | 335 | 0.016% | 28–79 | 0 |
| Full history | 17 | 5/5 | 1,062 | 0.052% | 22–132 | 1 |
| Recent 128 | 11 | 4/5 | 699 | 0.030% | 32–149 | 0 |

![One timeline for each program that reached level 2](level2_timelines.png)

Each row is one real program execution. The green dot is the first reward, and the green segment shows how long that program continued on level 2. Of the 34 entrants, **29 received game over after exactly 66 more actions**. The other five ran out of instructions after 5, 37, 38, 39 or 63 actions there. Also, 29 of the 34 entrants contained no observation checks. They continued a predetermined sequence of moves after the board changed. The archived observations record which colors changed anywhere in the frame. Locating the particular square or obstacle where a program lost would require positional or frame data. [Every entrant, including its program and stop reason](level2_programs.csv)

## What did the model imagine?

Every entrant's selected forecast ran for the full 25 actions. For 33 entrants the real first reward came later. **Across all 983,040 candidate forecasts, including alternatives that were never deployed, the consensus world model predicted zero level advances.** During scoring the constructor could therefore distinguish candidates through predictor disagreement, while the predicted game reward contributed zero. The initial warm-up also used randomized selection.

The exception in *timing* was full-history replay, seed 4, execution 1,857. Both the imagined and real program issued the same first 25 actions. It had no conditional instructions. The first observation error occurred at action 6. On action 22 the real game reported +1 and the model predicted zero. Actions 23, 24 and 25 were `action4 action1 action1` in both, and even their three resulting observation masks matched. The model had followed the instructions used on level 2 without recognizing the transition. In the real game that program issued 66 actions on the second board before game over. [All 25 steps of this forecast](samples.json)

This distinction held more generally. The imagined and actual **action IDs** matched through action 25 for all 34 entrants, including the five programs that contained sensor checks. In every one, at least one predicted **observation** already differed by action 10. A match in moves alone gives limited information about whether the model understands what the moves accomplished.

## How much of the experience trained the world model?

The neural model sampled at most 64 transitions from a trace on each update. We reconstructed the original sampling draws to count how many individual level-2 steps were used at least once by an ensemble member. A step counts once per real execution and action index, even if several members trained on it or replay sampled it again.

| Replay | Real level-2 steps collected | Distinct recorded steps used in training | Replay draws that included a trace with level-2 experience |
|---|---:|---:|---:|
| None | 335 | 196 | No replay |
| Full history | 1,062 | 534 | 1 / 2,560 |
| Recent 128 | 699 | 384 | 2 / 2,560 |

This gives two distinct bottlenecks. The model received few examples of what happens after entry and zero examples of a successful second clear. Meanwhile, scoring from reset stopped before almost every real transition to level 2. A longer imagination window would reach more of those instructions in principle. The observed errors within the first 25 steps leave its accuracy at longer horizons open. [Counts by seed](per_seed.csv)

## Sampled programs

The linked sample contains one uniformly drawn deployment per method and one uniformly drawn level-2 entrant per method. We used seed 703 on the ordered list of executions. The unrestricted draws use the same seed and execution index in all three methods. We separately identified execution 1,857 because it is the only real transition within the imagination window. [Program text, forecasts and outcomes](samples.json)

### No replay, seed 0, execution 2,517

This draw from the six entrants repeats the same movements regardless of what it observes. It first advanced on action 31 and received game over 66 actions later.

```text
DEF run m(
  REPEAT R=3 r(
    REPEAT R=6 r(
      REPEAT R=2 r( action3 action3 action3 action3 action1 r)
      REPEAT R=12 r( action3 action4 action1 action4 action1 action1 r)
    r)
    REPEAT R=2 r( REPEAT R=1 r( action3 action3 action3 r) action1 r)
    action3
  r)
  action1
m)
```

### Full-history replay, seed 4, execution 1,857

This is the action-22 exception. The sequence `action4 action1 action1 action1` was already repeating as the first board cleared.

```text
DEF run m(
  action2 REPEAT R=4 r( action3 r)
  REPEAT R=15 r(
    action1 REPEAT R=16 r( REPEAT R=11 r( action4 action1 action1 action1 r) action2 r) action2
  r)
  action1 REPEAT R=7 r( REPEAT R=9 r( REPEAT R=14 r( action4 action3 action2 r) r) r)
m)
```

### Recent replay, seed 0, execution 1,643

This unrestricted draw shows what an ordinary deployment could look like. It finished its 14 instructions on level 1 with zero reward. The model also imagined 14 actions.

```text
DEF run m(
  action3 action3
  REPEAT R=1 r( action3 action3 REPEAT R=6 r( action2 r) action2 action2 action3 r)
  action1
m)
```

## Reproduction

The analysis used the 15 saved search histories. For each, it initialized the decision-time model from the original seed and restored its learning trajectory using each real trace and recorded replay draw in order. It checked the imagined length, reward and combined score before learning from each sampled execution and each entrant. Final model update and training-example totals matched the original runs. Examining the saved traces and reconstructing the forecasts required **zero new game executions**. [Analysis code](../../../synthesis_study/ls20/neural_replay_traces.py)

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/rl-proxy-ls20-mpl
/private/tmp/rl-proxy-ls20-venv/bin/python -m synthesis_study.ls20.neural_replay_traces \
  --upstream /private/tmp/rl-proxy-karel-published
```
